"""Finite-height Meep waveguide adapter with explicit device selection.

The study schema owns supported-geometry validation. This adapter translates
the saved box geometry, not an illustrative extrusion of a 2D calculation.
Official API: https://meep.readthedocs.io/en/latest/Python_User_Interface/
"""
from __future__ import annotations

import math
import os
import platform
from pathlib import Path
import time

C_UM_PER_FS = 0.299792458


def run(config: dict, output_dir: Path) -> dict:
    from backend.solver_environment import native_gpu_lock, meep_volume_supported, extended_grid
    grid = extended_grid(config)
    if config.get("device") == "gpu":
        if not meep_volume_supported(config):
            raise ValueError("Only finite-height Ey sheet volumes support Meep CUDA. Modal and point studies use CPU only.")
        from backend.solver_environment import check_cuda_capacity
        with native_gpu_lock():
            if not grid:
                return _evolve(config, output_dir)
            import meep as mp
            if mp.__version__ != "1.37.0" or mp.is_single_precision() or output_dir is None:
                raise RuntimeError("Large guides require double-precision PyMeep 1.37.0 and an output folder.")
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            free = check_cuda_capacity(output_dir)
            result = _evolve(config, output_dir)
            result["free_mib"] = free
            return result
    if config.get("device") != "cpu":
        raise ValueError("Select CPU or NVIDIA explicitly.")
    return _evolve(config, output_dir)


def probe_volume():
    """Exercise a real six-face PML volume without a file or controller dependency."""
    axes = dict(x=6., y=3., z=3.)
    config = dict(solver="meep", device="gpu", schema_version=2, study_type="waveguide-3d",
                  wavelength_um=1.55, resolution=12, pml_um=.75, duration_fs=20., cladding_index=1.,
                  geometry=dict(domain=axes, objects=[dict(id="core", kind="box", rotation_deg=0.,
                      position=dict.fromkeys(axes,0.), size=dict(x=6., y=.75, z=.5), refractive_index=2.)]))
    result = run(config, None)
    return {k:result[k] for k in ("actual_device","device_name","meep_backend","time_steps",
                                 "actual_duration_fs","time_step_fs",
                                 "field_max_abs","dimensions","grid_shape","versions")}


def _evolve(config, output_dir):
    if config.get("study_type") != "waveguide-3d" or config.get("schema_version") != 2:
        raise ValueError("Expected a schema-version-2 finite-height waveguide study.")
    geometry = config["geometry"]
    objects = geometry["objects"]
    if any(obj["kind"] != "box" or obj["rotation_deg"] % 360 != 0 for obj in objects):
        raise ValueError("This 3D study supports axis-aligned boxes only.")
    by_id = {obj["id"]: obj for obj in objects}
    if "core" not in by_id or set(by_id) - {"core", "substrate"}:
        raise ValueError("This 3D study requires one core and an optional substrate.")

    started = time.perf_counter()
    if config.get("experiment"):
        # Meep seeds MPB deterministically. Fix the native reduction order as well
        # so the launcher and modal gauge replay in separate worker processes.
        for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            os.environ[variable] = "1"
    import meep as mp
    import numpy as np
    from .meep_adapter import _receipt, _selection, _Target
    from scripts.gpu_timing import StageTiming

    mp.verbosity(0)
    target = config["device"]
    options, hardware = _selection(mp, target)
    timer = StageTiming(_Target(target, hardware))
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    domain = geometry["domain"]
    core = by_id["core"]
    wavelength = float(config["wavelength_um"])
    resolution = int(config["resolution"])
    pml = float(config["pml_um"])
    duration = float(config["duration_fs"]) * C_UM_PER_FS
    drive = config.get("sheet_source") or {}
    polarization = drive.get("component", "Ey")
    amplitude = drive.get("amplitude", 1.)
    source_x = drive.get("x_um", -domain["x"] / 2 + pml + 0.5)
    cell = mp.Vector3(domain["x"], domain["y"], domain["z"])

    def source_profile(t):
        return -math.cos(2 * math.pi * t / wavelength) * min(1.0, max(0.0, t / (4 * wavelength)))

    # Material precedence is explicit and independent of editor list order.
    # Visibility is presentation state and does not exclude physical material.
    material_objects = []
    for object_id in ("substrate", "core"):
        if object_id not in by_id:
            continue
        obj = by_id[object_id]
        material_objects.append(mp.Block(
            size=mp.Vector3(*(obj["size"][axis] for axis in "xyz")),
            center=mp.Vector3(*(obj["position"][axis] for axis in "xyz")),
            material=mp.Medium(index=float(obj["refractive_index"])),
        ))
    experiment=config.get("experiment")
    from .meep_guide_ports import GuidePointSampler
    if experiment:
        from .meep_guide_ports import setup,detectors,readout
        sources,layers,aperture=setup(mp,config)
    else:
        sources=[mp.Source(mp.CustomSource(source_profile,start_time=0,center_frequency=1/wavelength),
            component=getattr(mp,polarization),amplitude=amplitude,center=mp.Vector3(source_x,core["position"]["y"],core["position"]["z"]),
            size=mp.Vector3(0,core["size"]["y"],core["size"]["z"]))]
        layers=[mp.PML(pml)]
    print("Meep 3D: initializing native fields and boundary layers",flush=True)
    sim=mp.Simulation(**options,cell_size=cell,dimensions=3,resolution=resolution,Courant=.5,
        default_material=mp.Medium(index=float(config["cladding_index"])),geometry=material_objects,
        boundary_layers=layers,sources=sources)
    monitors=detectors(mp,sim,config,aperture) if experiment else []
    probes=GuidePointSampler(mp,sim,config) if config.get("sheet_probes_um") or (experiment and experiment.get("field_probes_um")) else None
    sim.init_sim()
    if options and (sim.fields.backend_name()!=options["backend"]
                    or target=="gpu" and sim.fields.allow_cpu_fallback):
        raise RuntimeError("Meep 3D did not attach the selected backend.")
    grid = sim.fields.gv
    shape_native = [grid.nx(), grid.ny(), grid.nz()]
    if min(shape_native)<=0 or not math.isclose(sim.fields.dt, .5/resolution, rel_tol=1e-12):
        raise RuntimeError("Unexpected native Meep Yee grid or clock.")
    if target=="gpu" and shape_native != [round(domain[a]*resolution) for a in "xyz"]:
        raise RuntimeError("CUDA volume and requested cell counts differ.")
    initialized = time.perf_counter()
    print("Meep 3D: evolving the full vector Maxwell fields", flush=True)
    timer.begin_steps()
    try:
        with timer.step():
            if probes:
                sim.run(probes.sample,until=duration)
            else:
                sim.run(until=duration)
            # Complete any pending device work before stopping the elapsed clock.
            if not np.isfinite(sim.get_field_point(mp.Ey,mp.Vector3())):
                raise RuntimeError("Nonfinite synchronisation sample")
    finally:
        timer.end_steps()
    perf = timer.report(shape=shape_native, steps=sim.timestep(),
                        dt_seconds=sim.fields.dt/C_UM_PER_FS*1e-15,
                        spacing_um=1/resolution, pml_cells=pml*resolution)
    perf.update(compile_seconds=None,compile_note="Precompiled Meep. Driver compilation not isolated.",
                step_scope="3D stepping including final synchronising point read, excluding volume export.",
                native_grid_points=int(grid.ntot()))
    solved = time.perf_counter()
    clock = dict(time_steps=int(sim.timestep()), actual_duration_fs=float(sim.meep_time()/C_UM_PER_FS),
                 time_step_fs=float(sim.fields.dt/C_UM_PER_FS))
    if target == "gpu":
        from backend.solver_environment import meep_volume_clock_matches
        if not meep_volume_clock_matches(config, clock):
            raise RuntimeError("Meep CUDA did not reach the requested duration on the expected 3D clock.")
    volume = mp.Volume(center=mp.Vector3(), size=cell)
    fields = np.stack([
        np.asarray(sim.get_array(component=component, vol=volume), dtype=np.float32).transpose(2, 1, 0)
        for component in (mp.Ex, mp.Ey, mp.Ez)
    ])
    epsilon = np.asarray(sim.get_array(component=mp.Dielectric, vol=volume), dtype=np.float32).transpose(2, 1, 0)
    x_um, y_um, z_um, _ = sim.get_array_metadata(vol=volume)
    x_um, y_um, z_um = map(np.asarray, (x_um, y_um, z_um))
    shape = (len(z_um), len(y_um), len(x_um))
    if fields.shape != (3, *shape) or epsilon.shape != shape:
        raise RuntimeError("Meep 3D field/material arrays do not match their coordinate axes.")
    if not all(np.isfinite(array).all() for array in (fields, epsilon, x_um, y_um, z_um)):
        raise RuntimeError("Meep 3D returned non-finite numerical arrays.")
    if not np.any(fields if experiment else fields[1 if polarization=="Ey" else 2]):
        raise RuntimeError("Meep returned a zero field on the requested drive component.")
    arrays,observations=readout(mp,sim,config,monitors) if experiment else ({},{})
    if probes:
        point_arrays,point_metadata=probes.finish()
        arrays.update(point_arrays)
        observations.update(point_metadata)
    placement = _receipt(sim, target=="gpu")
    if output_dir is not None:
        np.savez_compressed(output_dir / "arrays.npz", **arrays, field=fields[1], fields=fields,
                            epsilon=epsilon, x_um=x_um, y_um=y_um, z_um=z_um)
    sim.reset_meep()
    finished = time.perf_counter()
    peak = float(np.max(np.abs(fields[1])))
    print(f"Meep 3D: saved {shape} [z,y,x] samples; max |Ey| = {peak:.6g}", flush=True)
    result = {
        "solver": "meep", "device": target, "actual_device": str(timer.target), "device_name": hardware,
        "performance": perf, **({"meep_backend": placement} if placement else {}),
        "versions": {"meep": mp.__version__, "numpy": np.__version__, "python": platform.python_version()},
        "dimensions": "3D", "field_component": "Ey", "field_components": ["Ex", "Ey", "Ez"],
        "array_order": "fields[component,z,y,x]; field and epsilon[z,y,x]",
        "field_units": "arbitrary electric-current source amplitude",
        "field_shape": list(shape), "grid_shape": [len(x_um), len(y_um), len(z_um)],
        "field_max_abs": peak, "frame_count": 0,
        **clock, "courant_factor": 0.5,
        "grid_spacing_um": 1 / resolution,
        "precision": "Meep float64 evolution; exported electric fields and epsilon float32",
        "timings": {"initialization_s": initialized - started, "compute_s": solved - initialized,
                    "export_s": finished - solved, "total_s": finished - started},
        "source": {"type": "uniform electric current sheet; not an eigenmode; bidirectional radiation",
                   "component": polarization, "x_um": source_x, "y_um": core["position"]["y"],
                   "z_um": core["position"]["z"], "width_um": core["size"]["y"],
                   "height_um": core["size"]["z"], "wavelength_um": wavelength,
                   "amplitude": amplitude, "startup_periods": 4,
                   "temporal_profile": "-cos(2*pi*t/T) * clip(t/(4*T),0,1)"},
        "boundaries": {"x": "PML both faces", "y": "PML both faces", "z": "PML both faces", "pml_um": pml},
        "material_sampling": "Meep subpixel smoothing enabled; Dielectric output is the harmonic mean of the permittivity eigenvalues; fields interpolated onto common output grid by get_array.",
        "field_sampling": "Meep get_array linearly interpolates all three electric components from the Yee lattice onto common cell-center coordinates; exported fields are float32 samples of the final solver state.",
        "material_precedence": [object_id for object_id in ("substrate", "core") if object_id in by_id],
        "assumptions": [
            "Finite-height, full 3D, lossless nondispersive isotropic dielectric guide.",
            "Core extends to the domain edges and through the x PML; no periodic or invariant direction.",
            "Final signed electric-field components are actual sampled solver output; no volume time animation is stored.",
            "Material visibility is a preview setting and does not remove a solid from the solve.",
            "The Meep current sheet and FDTDX directed plane are different injections; cross-solver field amplitudes are not calibrated.",
            "A finite-source demonstration, not a pure eigenmode, normalized transmission, or convergence certificate.",
            "Exported field and permittivity volumes include the absorbing PML region.",
        ],
    }
    result.update(observations)
    if experiment:
        result["native_reduction_threads"] = 1
        result["source"]={"type":"signed Gaussian dipoles or MPB modal sources","sources":experiment["sources"],
                          "frequency_per_um":1/wavelength,"fwidth_per_um":.6/wavelength,"cutoff":4}
        result["boundaries"]={**observations["boundary_axes"],"pml_um":pml,"transverse_bloch_k":0.}
        result["assumptions"]=["Lossless finite-height guide. Local MPB modes are projected on the configured planes.",
            "Modal powers are drive dependent. Degenerate members require a subspace comparison.",
            "The finite-time DFT requires a duration check for precision. The final signed volume and complex monitor fields are saved in arrays.npz."]
    return result
