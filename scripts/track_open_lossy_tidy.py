"""Identify measured open Tidy3D modes by native E/H overlap, preserving every candidate."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from check_open_lossy_tidy import (
    CLAD, CORE, K0, POINTS, WAVE, ModeSolver, RegularGridInterpolator,
    boundaries, math, native, np, overlap, sha, td,
)

PROTOCOL = Path("docs/verification/vector-lossy-tidy-tracking-protocol.json")
COMPONENTS = ("Ey", "Ez", "Hy", "Hz")


def dual_weights(axis):
    """Widths of dual cells about possibly nonuniform component sites."""
    mids = (axis[1:] + axis[:-1]) / 2
    return np.diff(np.r_[2 * axis[0] - mids[0], mids, 2 * axis[-1] - mids[-1]])


def occupied_material(simulation, solver, freq):
    """Audit the tensor components actually passed to this SDK's local mode solver."""
    output = {}
    for component in ("Ex", "Ey", "Ez"):
        sample = simulation.epsilon_on_grid(solver._solver_grid, component, freq)
        sample = sample.isel(x=0).transpose("y", "z")
        y, z = (sample.coords[axis].values for axis in ("y", "z"))
        a = (sample.values.real - CLAD ** 2) / (CORE ** 2 - CLAD ** 2)
        if max(abs(a - np.rint(a)).ravel()) > 1e-4 or a.min() < -1e-4 or a.max() > 1.0001:
            raise ValueError("The registered binary-material interpretation does not describe the SDK grid.")
        mask = a > .5
        dy, dz = dual_weights(y), dual_weights(z)
        area = dy[:, None] * dz[None, :] * mask
        output[component] = dict(area_um2=float(area.sum()),
            width_um=float(dy[mask.any(axis=1)].sum()), height_um=float(dz[mask.any(axis=0)].sum()),
            centroid_um=[float((area*y[:, None]).sum()/area.sum()), float((area*z[None, :]).sum()/area.sum())],
            n_core_sites=int(mask.sum()))
    return output


def acquire(raw, basis, res, offset, extinction):
    config = dict(resolution=res, grid_offset_cells=offset, extinction=extinction,
                  sdk=td.__version__, code_sha256=sha(Path(__file__)), protocol_sha256=sha(PROTOCOL))
    folder = raw / f"r{res}-offset{offset}-k{extinction}"
    folder.mkdir(parents=True, exist_ok=True)
    archive, marker = folder/"fields.npz", folder/"receipt.json"
    if marker.is_file():
        result = json.loads(marker.read_text())
        if result["config"] != config or result["fields_sha256"] != sha(archive):
            raise ValueError("Saved multiband comparison input or data changed.")
        return result
    if archive.exists():
        raise ValueError("An uncertified multiband archive exists.")
    _, identity, identity_sha = native(basis, 40, extinction)
    y, z = (boundaries(face + offset/res, 3., res) for face in (.25, .11))
    layers, freq = math.ceil(.4*res), td.C_0/WAVE
    medium = td.Medium.from_nk(n=CORE, k=extinction, freq=freq)
    simulation = td.Simulation(size=(.2, 3., 3.), run_time=1e-12, medium=td.Medium(permittivity=CLAD**2),
        structures=[td.Structure(geometry=td.Box(size=(td.inf, .5, .22)), medium=medium)],
        grid_spec=td.GridSpec(grid_x=td.UniformGrid(dl=.05), grid_y=td.CustomGridBoundaries(coords=y),
                              grid_z=td.CustomGridBoundaries(coords=z)),
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    solver = ModeSolver(simulation=simulation, plane=td.Box(size=(0, 3., 3.)),
        mode_spec=td.ModeSpec(target_neff=CORE+.1, num_modes=4, precision="double",
                              num_pml=(layers,layers)), freqs=[freq])
    material = occupied_material(simulation, solver, freq)
    start = perf_counter()
    data = solver.solve()
    wall = perf_counter() - start
    candidates = data.n_complex.values.ravel()
    if len(candidates) != 4:
        raise ValueError("Fewer than four requested modes returned.")
    fields = []
    for idx in range(len(candidates)):
        bundle = []
        for key in COMPONENTS:
            sample = getattr(data, key).isel(x=0, f=0, mode_index=idx).transpose("y","z")
            bundle.append(RegularGridInterpolator((sample.y.values,sample.z.values),
                                                 sample.values, bounds_error=True)(POINTS))
        fields.append(np.stack(bundle))
    scores = np.array([overlap(field, identity) for field in fields])
    order = np.argsort(scores)[::-1]
    selected = int(order[0])
    margin = float(scores[selected] - scores[order[1]])
    if not np.isfinite(fields).all() or not np.isfinite(candidates).all() or not np.isfinite(scores).all():
        raise ValueError("Field or propagation constant is nonfinite.")
    np.savez_compressed(archive, tangential_EH=fields, n_complex=candidates,
                        y_um=POINTS[:,0,0], z_um=POINTS[0,:,1], y_boundaries=y, z_boundaries=z)
    result = dict(config=config, local_cpu_wall_s=wall, material_grid=material, native_tracking_source_sha256=identity_sha,
        n_complex=[[float(n.real),float(n.imag)] for n in candidates], overlaps=scores.tolist(),
        selected_candidate=selected, margin=margin, identity_pass=bool(scores[selected]>=.95 and margin>=.05),
        fields_sha256=sha(archive))
    marker.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(res, offset, extinction, selected, candidates[selected], scores[selected], margin, round(wall,2), flush=True)
    return result


def compare(raw, basis):
    rows = []
    for res,offset in ((28,0.),(40,0.),(40,-.25),(40,.25),(80,0.)):
        cases = [acquire(raw,basis,res,offset,extinction) for extinction in (0.,.001)]
        indices = [complex(*row["n_complex"][row["selected_candidate"]]) for row in cases]
        effective_index = indices[0].real
        attenuation = 2*K0*(indices[1].imag-indices[0].imag)
        row = dict(resolution=res,grid_offset_cells=offset,measurements=cases,
            real_index=float(effective_index),incremental_power_attenuation_per_um=float(attenuation),
            identity_pass=all(item["identity_pass"] for item in cases))
        if res in (28,40):
            anchor = [native(basis,res,k)[0] for k in (0.,.001)]
            native_attenuation = 2*K0*(anchor[1].imag-anchor[0].imag)
            row["relative_real_index_error"] = float(abs(anchor[0].real/effective_index-1))
            row["relative_attenuation_error"] = float(abs(native_attenuation/attenuation-1))
            row["absolute_index_pass"] = row["relative_real_index_error"] <= .005 and row["identity_pass"]
            row["absolute_attenuation_pass"] = row["relative_attenuation_error"] <= .05 and row["identity_pass"]
        rows.append(row)
    medium,fine = (next(row for row in rows if row["resolution"]==res and row["grid_offset_cells"]==0) for res in (40,80))
    delta_n = abs(medium["real_index"]/fine["real_index"]-1)
    delta_alpha = abs(medium["incremental_power_attenuation_per_um"]/fine["incremental_power_attenuation_per_um"]-1)
    return dict(protocol_sha256=sha(PROTOCOL), cases=rows,external_mesh=dict(
        relative_real_index_change=delta_n,relative_attenuation_change=delta_alpha,
        pass_both=bool(delta_n<=.005 and delta_alpha<=.03 and medium["identity_pass"] and fine["identity_pass"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw","native","output"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    args.output.write_text(json.dumps(compare(args.raw,args.native),separators=(",",":"),allow_nan=False)+"\n")
