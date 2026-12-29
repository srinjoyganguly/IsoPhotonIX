"""Native Meep FDTD adapter for the bundled two-dimensional slab.

API references: https://meep.readthedocs.io/en/latest/Python_Tutorials/Basics/
and https://meep.readthedocs.io/en/latest/Python_User_Interface/#array-slices
No mode solve, power normalization, or transmission calculation is performed.
"""
from __future__ import annotations

import platform
import math
import os
from pathlib import Path
import time


# Meep uses c=1 and one spatial unit = 1 micrometre in this adapter.
C_UM_PER_FS = 0.299792458


class _Target:
    local_hardware_id = 0

    def __init__(self, platform, name):
        self.platform = platform
        self.device_kind = name

    def __str__(self):
        return "cuda:0" if self.platform == "gpu" else "CPU"


def _cuda_name():
    """Resolve CUDA ordinal zero after the driver's visibility filtering."""
    import ctypes as c
    lib = c.CDLL("libcuda.so.1")
    count, device = c.c_int(), c.c_int()
    name = c.create_string_buffer(256)
    if lib.cuInit(0) or lib.cuDeviceGetCount(c.byref(count)) or count.value != 1:
        raise RuntimeError("Meep requires one visible NVIDIA GPU. Check CUDA_VISIBLE_DEVICES.")
    if lib.cuDeviceGet(c.byref(device), 0) or lib.cuDeviceGetName(name, len(name), device):
        raise RuntimeError("Cannot identify CUDA device zero.")
    label = name.value.decode("ascii").strip()
    if "NVIDIA" not in label.upper():
        raise RuntimeError("Unverified NVIDIA device.")
    return label


def _selection(mp, target):
    if mp.is_single_precision() or mp.count_processors() != 1:
        raise RuntimeError("Use double-precision Meep in one process.")
    if not hasattr(mp.fields, "backend_name"):
        if target != "cpu" or os.getenv("MEEP_BACKEND") not in (None, "", "cpu"):
            raise RuntimeError("This Meep build supports CPU only. Install CUDA-enabled PyMeep.")
        return {}, "CPU"
    if target == "cpu":
        return {"backend": "cpu"}, "CPU"
    if target != "gpu" or os.getenv("MEEP_GPU_DEVICE", "0") != "0":
        raise ValueError("Select the single visible Meep GPU at ordinal zero.")
    return {"backend": "cuda", "allow_cpu_fallback": False}, _cuda_name()


def _receipt(sim, gpu):
    f = sim.fields
    if not gpu:
        if hasattr(f, "backend_name") and f.backend_name() != "cpu":
            raise RuntimeError("Meep CPU request changed backend.")
        return {}
    stats = f.backend_stats
    counts = {k: getattr(stats, k) for k in ("backend_steps", "fallback_steps", "uploads", "downloads")}
    if (f.backend_name() != "cuda" or f.allow_cpu_fallback
            or any(type(v) is not int or v < 0 for v in counts.values())
            or not counts["backend_steps"] or counts["fallback_steps"]
            or counts["backend_steps"] != sim.timestep()):
        raise RuntimeError("Meep did not verify every timestep on CUDA.")
    return dict(name="cuda", precision="double", processes=1, allow_cpu_fallback=False, **counts)


def probe_cuda():
    """Exercise the slab source, PML, field transfers and timestep counters in memory."""
    row = _solve(dict(schema_version=1, solver="meep", device="gpu", length_um=7,
                      height_um=4, core_width_um=.6, core_index=2, cladding_index=1,
                      wavelength_um=1.55, pml_um=.75, resolution=16, duration_fs=20), None)
    return dict(version=row["versions"]["meep"], actual_platform="gpu",
                **{k: row[k] for k in ("device_name", "actual_device", "meep_backend", "field_max_abs", "time_steps")})


def run(config: dict, output_dir: Path) -> dict:
    """Run Meep and save actual Ez/material samples in ``arrays.npz``.

    The caller owns schema validation and process isolation. The device guard is
    also enforced here so a direct adapter invocation cannot silently use CPU
    for a GPU request. Arrays use image order [y, x], coordinates are micrometres.
    """
    return _solve(config, Path(output_dir))


def _solve(config, output_dir):
    target = config.get("device")
    if (config.get("solver") != "meep" or config.get("schema_version") != 1
            or "study_type" in config or target not in ("cpu", "gpu")):
        raise ValueError("Select a version 1 Meep slab explicitly. Legacy Meep supports CPU only.")
    if target == "gpu":
        from backend.solver_environment import native_gpu_lock
        with native_gpu_lock():
            return _evolve(config, output_dir, target)
    return _evolve(config, output_dir, target)


def _evolve(config, output_dir, target):
    gpu = target == "gpu"
    started = time.perf_counter()
    import meep as mp
    import numpy as np

    mp.verbosity(0)
    from scripts.gpu_timing import StageTiming
    options, hardware = _selection(mp, target)
    clock = StageTiming(_Target(target, hardware))
    length = float(config["length_um"])
    height = float(config["height_um"])
    width = float(config["core_width_um"])
    wavelength = float(config["wavelength_um"])
    pml = float(config["pml_um"])
    resolution = int(config["resolution"])
    duration = float(config["duration_fs"]) * C_UM_PER_FS
    source_x = -length / 2 + pml + 0.5
    cell = mp.Vector3(length, height, 0)

    def source_profile(t):
        # Match FDTDX SingleFrequencyProfile's scalar four-period startup.
        # The physical injections still differ: current line versus E/H plane.
        ramp = min(1.0, max(0.0, t / (4 * wavelength)))
        return -math.cos(2 * math.pi * t / wavelength) * ramp

    print(f"Meep: initializing 2D Ez slab on {hardware}", flush=True)
    sim = mp.Simulation(
        **options,
        cell_size=cell,
        dimensions=2,
        resolution=resolution,
        Courant=0.5,
        default_material=mp.Medium(index=float(config["cladding_index"])),
        geometry=[mp.Block(size=mp.Vector3(mp.inf, width, mp.inf),
                           center=mp.Vector3(),
                           material=mp.Medium(index=float(config["core_index"])))],
        boundary_layers=[mp.PML(pml)],
        sources=[mp.Source(mp.CustomSource(source_profile, start_time=0,
                                          center_frequency=1 / wavelength),
                           component=mp.Ez,
                           center=mp.Vector3(source_x, 0, 0),
                           size=mp.Vector3(0, width, 0))],
    )
    sim.init_sim()
    if options and (sim.fields.backend_name() != options["backend"]
                    or gpu and sim.fields.allow_cpu_fallback):
        raise RuntimeError("Meep attached a different backend.")
    # grid_volume.nz() is zero for invariant z. Count a single physical layer.
    grid = sim.fields.gv
    if grid.nz() != 0 or not math.isclose(sim.fields.dt, 0.5 / resolution, rel_tol=1e-12):
        raise RuntimeError("Different native Meep slab clock or dimension.")
    initialized = time.perf_counter()
    volume = mp.Volume(center=mp.Vector3(), size=cell)
    frames: list = []
    times_fs: list[float] = []

    def sample(simulation):
        frames.append(np.asarray(simulation.get_array(component=mp.Ez, vol=volume),
                                 dtype=np.float32).T.copy())
        times_fs.append(float(simulation.meep_time() / C_UM_PER_FS))

    sample(sim)
    print("Meep: evolving Maxwell fields and recording 24 time intervals", flush=True)
    clock.begin_steps()
    try:
        with clock.step():
            sim.run(mp.at_every(duration / 24, sample), until=duration)
            # Reading the final electric field completes the last device step.
            if abs(times_fs[-1] - sim.meep_time() / C_UM_PER_FS) > 1e-6:
                sample(sim)
    finally:
        clock.end_steps()
    perf = clock.report(shape=(grid.nx(), grid.ny(), 1), steps=sim.timestep(),
                        dt_seconds=sim.fields.dt / C_UM_PER_FS * 1e-15,
                        spacing_um=1 / resolution, pml_cells=pml * resolution)
    perf.update(compile_seconds=None, compile_note="Precompiled Meep. Driver compilation not isolated.",
                step_scope="Meep run including frame readbacks, host callbacks and the final field sample.",
                native_grid_points=int(grid.ntot()))
    solved = time.perf_counter()
    field = np.asarray(sim.get_array(component=mp.Ez, vol=volume), dtype=np.float32).T
    epsilon = np.asarray(sim.get_array(component=mp.Dielectric, vol=volume), dtype=np.float32).T
    x_um, y_um, _, _ = sim.get_array_metadata(vol=volume)
    x_um, y_um = np.asarray(x_um), np.asarray(y_um)
    if field.shape != (len(y_um), len(x_um)) or epsilon.shape != field.shape:
        raise RuntimeError("Meep field/material coordinates do not match the exported arrays.")
    if not all(np.isfinite(a).all() for a in (field, epsilon, x_um, y_um, times_fs, *frames)):
        raise RuntimeError("Meep returned non-finite field or material samples.")
    if not np.any(field):
        raise RuntimeError("Meep returned an all-zero field; no result will be claimed.")
    receipt = _receipt(sim, gpu)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_dir / "arrays.npz", field=field, epsilon=epsilon,
                            x_um=x_um, y_um=y_um, frames=np.stack(frames),
                            times_fs=np.asarray(times_fs))
    finished = time.perf_counter()
    print(f"Meep: complete; {field.shape[1]} x {field.shape[0]} field samples; "
          f"max |Ez| = {np.max(np.abs(field)):.6g}", flush=True)
    return {
        "solver": "meep",
        "device": target,
        "actual_device": "cuda:0" if gpu else "CPU",
        **({"device_name": hardware, "meep_backend": receipt} if gpu else {}),
        "versions": {"meep": mp.__version__, "numpy": np.__version__,
                     "python": platform.python_version()},
        "performance": perf,
        "timings": {"initialization_s": initialized - started,
                    "compute_s": solved - initialized,
                    "export_s": finished - solved,
                    "total_s": finished - started},
        "field_component": "Ez",
        "field_units": "arbitrary source amplitude",
        "field_shape": list(field.shape),
        "field_min": float(field.min()),
        "field_max": float(field.max()),
        "field_max_abs": float(np.max(np.abs(field))),
        "frame_count": len(frames),
        "actual_duration_fs": float(sim.meep_time() / C_UM_PER_FS),
        "time_steps": int(sim.timestep()),
        "time_step_fs": 0.5 / resolution / C_UM_PER_FS,
        "courant_factor": 0.5,
        "grid_spacing_um": 1 / resolution,
        "precision": "Meep float64; exported field snapshots float32",
        "dimensions": "2D (invariant z)",
        "source": {"type": "uniform electric current line; continuous sinusoid",
                   "component": "Ez", "x_um": source_x, "y_um": 0,
                   "width_um": width, "wavelength_um": wavelength,
                   "amplitude": 1, "eigenmode": False,
                   "startup_periods": 4,
                   "temporal_profile": "-cos(2*pi*t/T) * clip(t/(4*T), 0, 1)"},
        "boundaries": {"x": "PML", "y": "PML", "z": "invariant", "pml_um": pml},
        "notes": ["Nondispersive, lossless isotropic dielectric slab.",
                  "Finite-time field snapshot; no convergence or transmission claim.",
                  "Meep injects an electric current line, unlike FDTDX's directed E/H plane source.",
                  "Absolute field amplitudes across the two solvers are not directly comparable.",
                  "The field map includes the absorbing PML region."],
    }
