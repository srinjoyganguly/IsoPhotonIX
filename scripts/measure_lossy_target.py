"""Acquire single-target binary-guide controls on one local Tidy3D CPU process."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
from time import perf_counter
from uuid import uuid4

import scipy

import check_open_lossy_tidy as original
from check_open_lossy_tidy import (
    CLAD, CORE, POINTS, WAVE, ModeSolver, boundaries, fields_from_sampler, native, np, sha, td,
)
from track_open_lossy_tidy import dual_weights

PROTOCOL = Path("docs/verification/vector-lossy-target-protocol.json")
K = (0., .001)
RES = 80


def pinned_data():
    files = {}
    for name, expected in json.loads(PROTOCOL.read_bytes())["pins"].items():
        path = PROTOCOL.with_name(name)
        if sha(path) != expected:
            raise ValueError(f"Prior evidence changed in {name}.")
        files[name] = json.loads(path.read_bytes())
    return files


def valid_field(field):
    return (field.shape == (4, *POINTS.shape[:2]) and np.isfinite(field).all()
            and min(np.linalg.norm(f) for f in (field[:2], field[2:])) > 0)


def read_fields(path, digest, res, span, n):
    if sha(path) != digest:
        raise ValueError(f"Field archive changed in {path.parent}.")
    with np.load(path, allow_pickle=False) as archive:
        fields = archive["tangential_EH"]
        if (not valid_field(fields) or not np.isfinite(n)
                or not np.array_equal(archive["y_um"], POINTS[:, 0, 0])
                or not np.array_equal(archive["z_um"], POINTS[0, :, 1])
                or any(not np.array_equal(archive[axis], boundaries(face, span, res))
                       for axis, face in (("y_boundaries", .25), ("z_boundaries", .11)))):
            raise ValueError("Field aperture or grid changed.")
    return fields


def controls(step, basis):
    records = pinned_data()
    cases = records["vector-lossy-default-refinement.json"]["cases"]
    single = records["vector-lossy-tidy.json"]["cases"]
    references, previous = {}, {}
    for res in (40, RES):
        raw = basis if res == 40 else step/"fine-shared-tensor/native"
        anchors = next(c["observations"] for c in cases if c["resolution"] == res)
        stages = next(c["measurements"] for c in single if c["resolution"] == res and c["span_um"] == 3.)
        for k, obs, stage in zip(K, anchors, stages, strict=True):
            folder = step/"independent-lossy-tidy"/f"r{res}-w3.0-k{k}"
            n, fields, digest = native(raw, res, k)
            idx = complex(*stage["n_eff"])
            config = stage["config"]
            if (digest != obs["native_archive_sha256"] or n != complex(*obs["native_n"])
                    or not valid_field(fields) or stage != json.loads((folder/"receipt.json").read_bytes())
                    or stage["fields_sha256"] != obs["external_archive_sha256"]
                    or idx != complex(*obs["external_n"]) or obs["k"] != k or config["k"] != k
                    or config["source_sha256"] != sha(Path(original.__file__))
                    or config["protocol_sha256"] != sha(original.PROTOCOL)):
                raise ValueError("Original stage identity changed.")
            references[res, k] = n, fields, digest
            previous[res, k] = idx, read_fields(folder/"fields.npz", stage["fields_sha256"], res, 3., idx), stage
    rejected = records["vector-lossy-cluster.json"]["cases"]
    for row in rejected:
        if row["resolution"] == RES:
            file = step/"tracked-lossy-tidy"/f"r80-offset0.0-k{row['extinction']}"/"fields.npz"
            if sha(file) != row["original_fields_sha256"]:
                raise ValueError("Saved multiband field changed.")
    return references, previous


def stages():
    """The original nominal 3 um target pair is read only."""
    for span, target in ((5., 1.8), (3., 1.7), (3., 1.9)):
        for k in K:
            yield span, target, k, 0.
    for span in (3., 5.):
        for delta in (-.001, .001):
            yield span, 1.8, 0., delta
    for target in (1.7, 1.9):
        for k in K:
            yield 5., target, k, 0.


def setup(span, target, k, delta):
    freq, n = td.C_0/WAVE, float(CORE + delta)
    y, z = (boundaries(face, span, RES) for face in (.25, .11))
    silicon = td.Medium.from_nk(n=n, k=k, freq=freq)
    core = complex(n, k)**2
    if abs(complex(silicon.eps_model(freq)) - core) > 1e-10:
        raise ValueError("Index perturbation was not applied.")
    sim = td.Simulation(size=(.2, span, span), run_time=1e-12,
        medium=td.Medium(permittivity=CLAD**2),
        structures=[td.Structure(geometry=td.Box(size=(td.inf, .5, .22)), medium=silicon)],
        grid_spec=td.GridSpec(grid_x=td.UniformGrid(dl=.05), grid_y=td.CustomGridBoundaries(coords=y),
                              grid_z=td.CustomGridBoundaries(coords=z)),
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    layers = 32
    solver = ModeSolver(simulation=sim, plane=td.Box(size=(0., span, span)),
        mode_spec=td.ModeSpec(num_modes=1, target_neff=target, precision="double",
                              num_pml=(layers, layers)), freqs=[freq])
    for name, axis, face in (("y", y, .25), ("z", z, .11)):
        nodes = np.asarray(getattr(solver._solver_grid.boundaries, name))
        ref = boundaries(face, 3., RES)
        if (not np.allclose(nodes, axis, atol=1e-12, rtol=0)
                or not np.allclose([nodes[layers]-nodes[0], nodes[-1]-nodes[-1-layers]], .4, atol=1e-12, rtol=0)
                or not np.array_equal(axis[abs(axis) <= .65], ref[abs(ref) <= .65])):
            raise ValueError("Physical grid, absorber or truncation mismatch.")
    areas = []
    for key in ("Ex", "Ey", "Ez"):
        eps = sim.epsilon_on_grid(solver._solver_grid, key, freq).isel(x=0).transpose("y", "z")
        mask = np.abs(eps.values - core) < 2e-5
        if not np.all(mask | (np.abs(eps.values - CLAD**2) < 2e-5)):
            raise ValueError("Material grid differs from the registered binary geometry.")
        area = dual_weights(eps.y.values)[:, None] * dual_weights(eps.z.values)[None, :]
        areas.append(float(area[mask].sum()))
    # The 3 um r80 multiband receipts give these same unperturbed binary masks.
    if not np.allclose(areas, [.1190397727272727, .11613636363636365, .1127629419191919],
                       rtol=0, atol=1e-12):
        raise ValueError(f"Binary core area changed at the Yee sites {areas}.")
    return solver, y, z, areas


def config(stage):
    span, target, k, delta = stage
    return dict(resolution=RES, target=target, span_um=span, k=k, delta_core=delta,
                protocol_sha256=sha(PROTOCOL), source_sha256=sha(Path(__file__)),
                sampler_sha256=sha(Path(original.__file__)),
                sdk=td.__version__, scipy=scipy.__version__, numpy=np.__version__)


def stage_dir(root, stage):
    span, target, k, delta = stage
    return root/f"r80-w{span}-n{target}-k{k}-d{delta}"


def restore(root, stage):
    folder = stage_dir(root, stage)
    row = json.loads((folder/"receipt.json").read_bytes())
    if row["config"] != config(stage):
        raise ValueError(f"Stage identity changed in {folder}.")
    idx = complex(*row["n_eff"])
    return idx, read_fields(folder/"fields.npz", row["fields_sha256"], RES, stage[0], idx), row


def acquire(root, stage):
    folder = stage_dir(root, stage)
    if (folder/"receipt.json").exists():
        restore(root, stage)
        print("Verified checkpoint", folder.name, flush=True)
        return
    folder.mkdir()
    start = perf_counter()
    job = dict(config=config(stage), job_id=uuid4().hex, device="local CPU")
    (folder/"start.json").write_text(json.dumps(job)+"\n")
    print("Starting", folder.name, job["job_id"], flush=True)
    solver, y, z, areas = setup(*stage)
    before = perf_counter()
    result = solver.solve()
    wall = perf_counter() - before
    idx = complex(result.n_complex.values.item())
    fields = fields_from_sampler(result)
    if not valid_field(fields) or not np.isfinite(idx):
        raise ValueError("Empty or nonfinite result.")
    path = folder/"fields.npz"
    with path.open("xb") as out:
        np.savez_compressed(out, tangential_EH=fields, y_um=POINTS[:, 0, 0], z_um=POINTS[0, :, 1],
                            y_boundaries=y, z_boundaries=z)
    row = dict(**job, fields_sha256=sha(path), n_eff=[idx.real, idx.imag],
               grid_shape=[len(y)-1, len(z)-1], area_um2_Ex_Ey_Ez=areas,
               solver_wall_s=wall, stage_wall_s=perf_counter()-start,
               process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (folder/"receipt.json").open("x") as out:
        out.write(json.dumps(row, allow_nan=False)+"\n")
    restore(root, stage)
    print("Finished", folder.name, idx, round(wall, 2), row["process_peak_rss_KiB"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "step", "basis"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if td.__version__ != "2.11.2":
        raise ValueError("Use the registered Tidy3D 2.11.2 local installation.")
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    controls(args.step, args.basis)
    args.root.mkdir(exist_ok=True, parents=True)
    with (args.root/".acquisition.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for point in stages():
            acquire(args.root, point)
