"""Repeat the fractional strip study after bisecting only the central z cells."""
import argparse
import fcntl
import itertools
import json
import os
from pathlib import Path
import resource
from time import perf_counter
from uuid import uuid4

import numpy as np

if __package__:
    from . import measure_lossy_origin as base
else:
    import measure_lossy_origin as base

RULE = Path("docs/verification/vector-lossy-vertical-protocol.json")
HELD = ((.125, .375), (.375, .125))
ORIGINS = tuple(sorted((*base.ORIGINS, *HELD)))
ARMS = ("fractional",)


def stages():
    for res, origin, k in itertools.product((40, 80), ORIGINS, base.K):
        yield base.Stage(res, origin, "fractional", k)


def bisect(axis):
    """Keep every original boundary, inserting only inner midpoints."""
    inner = axis[abs(axis) <= .65]
    if not np.array_equal(inner[[0, -1]], [-.65, .65]):
        raise ValueError("No exact central grid transition.")
    return np.sort(np.r_[axis, (inner[1:]+inner[:-1])/2])


def axes(s):
    from check_open_lossy_tidy import boundaries
    y = base.shifted(boundaries(.25, 3., s.res), s.res, s.origin[0])
    z = base.shifted(bisect(boundaries(.11, 3., s.res)), s.res, s.origin[1]/2)
    return y, z


def construct(s):
    from check_lossy_interface import fractions
    from check_open_lossy_tidy import CORE, CLAD, WAVE, ModeSolver, td
    y, z = axes(s)
    freq = td.C_0/WAVE
    core, bg = complex(CORE, s.k)**2, CLAD**2
    materials, expected, areas = {}, {}, {}
    for key, axis in zip(("Ex", "Ey", "Ez"), ("xx", "yy", "zz"), strict=True):
        yy = (y[1:]+y[:-1])/2 if key == "Ey" else y[:-1]
        zz = (z[1:]+z[:-1])/2 if key == "Ez" else z[:-1]
        fy, dy = fractions(y, yy, key == "Ey", .25)
        fz, dz = fractions(z, zz, key == "Ez", .11)
        areas[key] = float((dy@fy)*(dz@fz))
        if abs(areas[key]-.11) > 1e-12:
            raise ValueError("Guide area mismatch.")
        fy, fz = fy[:, None], fz[None, :]
        if key == "Ex":
            eps = bg+fy*fz*(core-bg)
        elif key == "Ey":
            eps = (1-fz)*bg + fz/(fy/core+(1-fy)/bg)
        else:
            eps = (1-fy)*bg + fy/(fz/core+(1-fz)/bg)
        expected[key] = yy, zz, eps
        coords = dict(x=[-.2, .2], y=np.r_[-1.6, yy, 1.6], z=np.r_[-1.6, zz, 1.6])
        values = np.repeat(np.pad(eps, 1, mode="edge")[None], 2, axis=0)
        data = td.SpatialDataArray(values, coords=coords)
        materials[axis] = td.CustomMedium.from_eps_raw(data, freq=freq, interp_method="nearest")
    tensor = td.CustomAnisotropicMedium(**materials)
    sim = td.Simulation(size=(.2, 3., 3.), run_time=1e-12, medium=td.Medium(permittivity=bg),
        structures=[td.Structure(geometry=td.Box(size=(.3, 3.1, 3.1)), medium=tensor)],
        grid_spec=td.GridSpec(grid_x=td.UniformGrid(dl=.05), grid_y=td.CustomGridBoundaries(coords=y),
                              grid_z=td.CustomGridBoundaries(coords=z)),
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    solver = ModeSolver(simulation=sim, plane=td.Box(size=(0., 3., 3.)), freqs=[freq],
        mode_spec=td.ModeSpec(num_modes=1, precision="double", target_neff=1.8,
                              num_pml=(int(.4*s.res),)*2))
    grid = solver._solver_grid
    if not np.array_equal(grid.boundaries.y, y) or not np.array_equal(grid.boundaries.z, z):
        raise ValueError("Mesh changed.")
    actual, error = {}, 0.
    for key, (yy, zz, eps) in expected.items():
        cells = sim.epsilon_on_grid(grid, key, freq).isel(x=0).transpose("y", "z")
        if (not np.array_equal(cells.y.values, yy) or not np.array_equal(cells.z.values, zz)
                or not np.allclose(cells.values, eps, rtol=0, atol=2e-5)):
            raise ValueError("Constitutive tensor changed.")
        actual[key] = cells.values
        error = max(error, float(abs(actual[key]-eps).max()))
    return solver, actual, areas, error


def controls(step, basis, previous):
    from check_open_lossy_tidy import sha
    for file, digest in json.loads(RULE.read_bytes())["pins"].items():
        if sha(Path(file)) != digest:
            raise ValueError(f"Unexpected source {file}.")
    refs, old, _ = base.controls(step, basis, previous)
    return refs, old, {}


def config(s):
    from check_open_lossy_tidy import sha
    return dict(base.config(s), source=sha(Path(__file__)), protocol=sha(RULE))


def restore(root, s):
    import measure_lossy_target as m
    folder, path = root/s.name, root/s.name/"fields.npz"
    row = json.loads((folder/"receipt.json").read_bytes())
    start = json.loads((folder/"start.json").read_bytes())
    if (row["config"] != config(s) or row["fields_sha256"] != m.sha(path)
            or start != {key: row[key] for key in ("job_id", "config", "device")}
            or row["device"] != "local CPU" or not 0 <= row["sample_error"] <= 2e-5
            or not 0 < row["solver_wall_s"] <= row["stage_wall_s"] or row["process_peak_rss_KiB"] <= 0):
        raise ValueError("Vertical checkpoint mismatch.")
    n = complex(*row["n_eff"])
    y, z = axes(s)
    with np.load(path, allow_pickle=False) as file:
        field = file["tangential_EH"]
        if (file["n_eff"].item() != n or not np.isfinite(n) or not m.valid_field(field)
                or not np.array_equal(file["y_boundaries"], y) or not np.array_equal(file["z_boundaries"], z)
                or not np.array_equal(file["y_um"], m.POINTS[:, 0, 0])
                or not np.array_equal(file["z_um"], m.POINTS[0, :, 1])):
            raise ValueError("Invalid vertical field.")
    return n, field, row


def acquire(root, s):
    import measure_lossy_target as m
    folder = root/s.name
    if (folder/"receipt.json").exists():
        restore(root, s)
        print("Verified", s.name, flush=True)
        return
    folder.mkdir()
    start = perf_counter()
    job = dict(config=config(s), device="local CPU", job_id=uuid4().hex)
    (folder/"start.json").write_text(json.dumps(job)+"\n")
    print("Starting", s.name, job["job_id"], flush=True)
    solver, eps, areas, error = construct(s)
    y, z = axes(s)
    before = perf_counter()
    result = solver.solve()
    elapsed = perf_counter()-before
    n = complex(result.n_complex.values.item())
    field = m.fields_from_sampler(result)
    if not np.isfinite(n) or not m.valid_field(field):
        raise ValueError("Invalid modal solution.")
    path = folder/"fields.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, n_eff=n, tangential_EH=field, y_boundaries=y, z_boundaries=z,
                            y_um=m.POINTS[:, 0, 0], z_um=m.POINTS[0, :, 1], **eps)
    row = dict(**job, fields_sha256=m.sha(path), n_eff=[n.real, n.imag], shape=[len(y)-1, len(z)-1],
               areas_um2=areas, sample_error=error, solver_wall_s=elapsed, stage_wall_s=perf_counter()-start,
               process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (folder/"receipt.json").open("x") as stream:
        stream.write(json.dumps(row, allow_nan=False)+"\n")
    restore(root, s)
    print("Finished", s.name, n, elapsed, row["process_peak_rss_KiB"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "step", "basis", "previous"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--lane", choices=(0, 1), type=int, required=True)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    controls(args.step, args.basis, args.previous)
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root/f".lane-{args.lane}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in list(stages())[args.lane::2]:
            if args.dry:
                print(stage.name, *construct(stage)[2:], flush=True)
            else:
                acquire(args.root, stage)
