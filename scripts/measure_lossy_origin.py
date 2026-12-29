"""Acquire registered transverse-grid shifts of one local lossy waveguide mode."""
import argparse
import fcntl
import gzip
import itertools
import json
import os
from pathlib import Path
import resource
from time import perf_counter
from typing import NamedTuple
from uuid import uuid4

import numpy as np

RULE = Path("docs/verification/vector-lossy-origin-protocol.json")
ORIGINS = tuple(itertools.product((0., .25, .5), repeat=2))
ARMS = ("binary", "fractional")
K = (0., .001)
ZERO, HALF = ORIGINS[0], ORIGINS[-1]


class Stage(NamedTuple):
    res: int
    origin: tuple
    arm: str
    k: float
    span: float = 3.
    delta: float = 0.

    @property
    def name(self):
        y, z = self.origin
        return f"{self.arm}-r{self.res}-y{y}-z{z}-k{self.k}-w{self.span}-d{self.delta}"

    @property
    def replay(self):
        return self.origin == ZERO and self.span == 3.


def stages():
    for res in (40, 80):
        for origin, arm, k in itertools.product(ORIGINS, ARMS, K):
            yield Stage(res, origin, arm, k)
        for origin, k in itertools.product((ZERO, HALF), K):
            yield Stage(res, origin, "fractional", k, 5.)
        for delta in (-.001, .001):
            yield Stage(res, HALF, "fractional", 0., delta=delta)


def shifted(axis, res, q):
    """Translate the inner grid, leaving both absorbing layers fixed."""
    weights = np.clip((1.1-abs(axis))/.45, 0., 1.)
    moved = axis + q/res * weights
    layers = int(.4*res)
    if (np.min(np.diff(moved)) <= 0 or not np.array_equal(axis[:layers+1], moved[:layers+1])
            or not np.array_equal(axis[-layers-1:], moved[-layers-1:])
            or not np.allclose([moved[layers]-moved[0], moved[-1]-moved[-layers-1]], .4,
                               rtol=0, atol=1e-12)):
        raise ValueError("Invalid grid or displaced PML.")
    return moved


def axes(s):
    from check_open_lossy_tidy import boundaries
    return [shifted(boundaries(face, s.span, s.res), s.res, q)
            for face, q in zip((.25, .11), s.origin, strict=True)]


def material(s, y, z, samples):
    """Audit the SDK box and build each diagonal component on its own dual cells."""
    from check_lossy_interface import fractions
    from check_open_lossy_tidy import CORE, CLAD
    core, bg = complex(CORE+s.delta, s.k)**2, CLAD**2
    arrays, areas = {}, {}
    for key, data in samples.items():
        yy, zz = data.y.values, data.z.values
        binary = data.values
        silicon = abs(binary-core) <= 2e-5
        distance = np.maximum(abs(yy[:, None])-.25, abs(zz[None, :])-.11)
        if (not np.all(silicon | (abs(binary-bg) <= 2e-5))
                or np.any(silicon & (distance > 1e-10)) or np.any(~silicon & (distance < -1e-10))):
            raise ValueError("Unexpected binary material or guide position.")
        fy, dy = fractions(y, yy, key == "Ey", .25)
        fz, dz = fractions(z, zz, key == "Ez", .11)
        fy, fz = fy[:, None], fz[None, :]
        weights = dy[:, None]*dz[None, :]
        area = float((weights*fy*fz).sum())
        if abs(area-.11) > 1e-12:
            raise ValueError("The silicon cross-section changed.")
        areas[key] = dict(fractional=area, binary=float(weights[silicon].sum()))
        if s.arm == "binary":
            arrays[key] = np.where(silicon, core, bg)
        elif key == "Ex":
            arrays[key] = bg + fy*fz*(core-bg)
        elif key == "Ey":
            arrays[key] = bg + fz*(1/(fy/core + (1-fy)/bg) - bg)
        else:
            arrays[key] = bg + fy*(1/(fz/core + (1-fz)/bg) - bg)
    return arrays, areas


def construct(s):
    from check_open_lossy_tidy import td, CORE, CLAD, ModeSolver, WAVE
    y, z = axes(s)
    freq = td.C_0/WAVE
    box = td.Box(size=(td.inf, .5, .22))
    medium = td.Medium.from_nk(n=float(CORE+s.delta), k=s.k, freq=freq)
    sim = td.Simulation(size=(.2, s.span, s.span), run_time=1e-12,
        medium=td.Medium(permittivity=CLAD**2), structures=[td.Structure(geometry=box, medium=medium)],
        grid_spec=td.GridSpec(grid_x=td.UniformGrid(dl=.05), grid_y=td.CustomGridBoundaries(coords=y),
                              grid_z=td.CustomGridBoundaries(coords=z)),
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    solver = ModeSolver(simulation=sim, plane=td.Box(size=(0., s.span, s.span)), freqs=[freq],
        mode_spec=td.ModeSpec(num_modes=1, precision="double", target_neff=1.8,
                              num_pml=(int(.4*s.res),)*2))

    def sample(model):
        grid = model._solver_grid
        if not np.array_equal(grid.boundaries.y, y) or not np.array_equal(grid.boundaries.z, z):
            raise ValueError("SDK changed the fitted mesh.")
        return {key: model.simulation.epsilon_on_grid(grid, key, freq).isel(x=0).transpose("y", "z")
                for key in ("Ex", "Ey", "Ez")}

    original = sample(solver)
    expected, areas = material(s, y, z, original)
    if s.arm == "fractional":
        tensors = {}
        for key, component in zip(("Ex", "Ey", "Ez"), ("xx", "yy", "zz"), strict=True):
            data = original[key]
            # Constant exterior extensions keep the declared medium covered up to the outer faces.
            coords = dict(x=[-.2, .2], y=np.r_[y[0]-.1, data.y.values, y[-1]+.1],
                          z=np.r_[z[0]-.1, data.z.values, z[-1]+.1])
            values = np.repeat(np.pad(expected[key], 1, mode="edge")[None], 2, axis=0)
            array = td.SpatialDataArray(values, coords=coords)
            tensors[component] = td.CustomMedium.from_eps_raw(array, freq=freq, interp_method="nearest")
        fill = td.Structure(geometry=td.Box(size=(.3, s.span+.1, s.span+.1)), medium=td.CustomAnisotropicMedium(**tensors))
        solver = solver.updated_copy(simulation=sim.updated_copy(structures=[fill]))
    actual = {key: val.values for key, val in sample(solver).items()}
    error = max(float(abs(actual[key]-eps).max()) for key, eps in expected.items())
    if not np.isfinite(error) or error > 2e-5:
        raise ValueError("Tensor sample error exceeds the registered limit.")
    return solver, actual, areas, error


def controls(step, basis, previous):
    import measure_lossy_target as m
    from check_lossy_interface import RULE as prior
    if m.td.__version__ != "2.11.2":
        raise ValueError("Use the registered local SDK.")
    for name, digest in json.loads(RULE.read_bytes())["pins"].items():
        if m.sha(Path(name)) != digest:
            raise ValueError(f"Changed origin study input {name}.")
    refs, old = m.controls(step, basis)
    report = json.loads(gzip.decompress(prior.with_name("vector-lossy-interface.json.gz").read_bytes()))
    inherited = {}
    for case in report["cases"]:
        if case["arm"] == "binary" and not case["binary_replay_pass"]:
            raise ValueError("Original binary comparison was ineligible.")
        for row in case["stages"]:
            c = row["config"]
            folder = previous/f"{c['arm']}-r{c['res']}-k{c['k']}"
            if row != json.loads((folder/"receipt.json").read_bytes()):
                raise ValueError("Previous interface receipt changed.")
            stage = Stage(c["res"], ZERO, c["arm"], c["k"])
            n = complex(*row["n_eff"])
            field = m.read_fields(folder/"fields.npz", row["fields_sha256"], c["res"], 3., n)
            inherited[stage] = n, field, row
    if set(inherited) != {s for s in stages() if s.replay}:
        raise ValueError("Incomplete controls.")
    return refs, old, inherited


def config(s):
    import measure_lossy_target as m
    return dict(stage=list(s._replace(origin=list(s.origin))), source=m.sha(Path(__file__)),
                protocol=m.sha(RULE), tidy3d=m.td.__version__, scipy=m.scipy.__version__, numpy=np.__version__)


def restore(root, s):
    import measure_lossy_target as m
    folder = root/s.name
    path = folder/"fields.npz"
    row = json.loads((folder/"receipt.json").read_bytes())
    start = json.loads((folder/"start.json").read_bytes())
    if (row["config"] != config(s) or start != {k: row[k] for k in ("job_id", "config", "device")}
            or row["device"] != "local CPU" or row["fields_sha256"] != m.sha(path)
            or not 0 < row["solver_wall_s"] <= row["stage_wall_s"] or row["process_peak_rss_KiB"] <= 0
            or not 0 <= row["sample_error"] <= 2e-5):
        raise ValueError(f"Invalid checkpoint in {s.name}.")
    n = complex(*row["n_eff"])
    y, z = axes(s)
    with np.load(path, allow_pickle=False) as saved:
        field = saved["tangential_EH"]
        if (saved["n_eff"].item() != n or not np.isfinite(n) or not m.valid_field(field)
                or not np.array_equal(saved["y_um"], m.POINTS[:, 0, 0])
                or not np.array_equal(saved["z_um"], m.POINTS[0, :, 1])
                or not np.array_equal(saved["y_boundaries"], y)
                or not np.array_equal(saved["z_boundaries"], z)):
            raise ValueError("Modal field or grid mismatch.")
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
    wall = perf_counter()-before
    n = complex(result.n_complex.values.item())
    field = m.fields_from_sampler(result)
    if not m.valid_field(field) or not np.isfinite(n):
        raise ValueError("Nonfinite mode or invalid field.")
    path = folder/"fields.npz"
    with path.open("xb") as out:
        np.savez_compressed(out, n_eff=n, tangential_EH=field, y_boundaries=y, z_boundaries=z,
                            y_um=m.POINTS[:, 0, 0], z_um=m.POINTS[0, :, 1], **eps)
    row = dict(**job, n_eff=[n.real, n.imag], fields_sha256=m.sha(path), sample_error=error,
               areas_um2=areas, shape=[len(y)-1, len(z)-1], solver_wall_s=wall,
               stage_wall_s=perf_counter()-start, process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (folder/"receipt.json").open("x") as output:
        output.write(json.dumps(row, allow_nan=False)+"\n")
    restore(root, s)
    print("Finished", s.name, n, wall, row["process_peak_rss_KiB"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "step", "basis", "previous"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--lane", type=int, choices=(0, 1), required=True)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    controls(args.step, args.basis, args.previous)
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root/f".lane-{args.lane}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        points = [s for s in stages() if not s.replay]
        for stage in points[args.lane::2]:
            if args.dry:
                print(stage.name, *construct(stage)[2:], flush=True)
            else:
                acquire(args.root, stage)
