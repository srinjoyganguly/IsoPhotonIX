"""Add read-only directional cuts to the signed, source-frozen ring time stepper."""
import argparse
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/verification/ring-directional-cuts-protocol.json"
SOLVER = "e0dbb8823f437b010c0ce24ef2c193ea52e22c76e0f8a1e14cc158457d1a9751"
ANGLES = np.arange(-90, 270, 45)
OFFSETS = np.array([[.5, 0, 0], [0, .5, 0], [0, 0, .5],
                    [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def surfaces(g):
    r = g["resolution"]
    centre = np.array(g["shape"]) / 2
    samples = np.arange(2 * g["half_ap"])
    u = (g["ports"][0][1] + samples - centre[1]) / r + g["bus_y_um"]
    z = (g["ports"][0][2] + samples + .5 - centre[2]) / r
    ui, zi = np.flatnonzero(abs(u) <= .60), np.flatnonzero(abs(z) <= .60)
    u, z = u[ui], z[zi]
    theta = np.deg2rad((ANGLES[:, None] + [-2, 0, 2]).ravel())
    # Both acquisitions observe the *device* centre, even in the absence of the ring.
    radius = g["radius_um"] - u
    x = .5/r + np.cos(theta[:, None]) * radius
    y = np.sin(theta[:, None]) * radius
    x = np.vstack((x, np.ones_like(u)))
    y = np.vstack((y, u - g["bus_y_um"]))
    xyz = np.stack(np.broadcast_arrays(x[:, :, None], y[:, :, None], z), axis=-1)
    return dict(xyz_grid=centre + xyz*r, u_um=u, z_um=z, ui=ui, zi=zi,
                theta=np.append(theta, -np.pi/2))


def stencil(xyz, shape, offset):
    coords = xyz - offset
    base = np.floor(coords).astype(np.int32)
    if np.any(base < 0) or np.any(base+1 >= shape):
        raise ValueError("Cut is outside the Yee lattice")
    frac = coords - base
    corners = np.indices((2, 2, 2)).reshape(3, -1).T
    indices = base[..., None, :] + corners
    linear = np.ravel_multi_index(np.moveaxis(indices, -1, 0), shape)
    weights = np.prod(np.where(corners, frac[..., None, :], 1-frac[..., None, :]), axis=-1)
    return linear.astype(np.int32), weights.astype(np.float32)


def make_observer(grid, g, jnp):
    stencils = [tuple(map(jnp.asarray, stencil(grid["xyz_grid"], g["shape"], off))) for off in OFFSETS]
    c = jnp.asarray(np.cos(grid["theta"])[:, None, None], dtype=jnp.float32)
    s = jnp.asarray(np.sin(grid["theta"])[:, None, None], dtype=jnp.float32)

    def read(new, old):
        def sample(field, component):
            ix, w = stencils[component]
            return (field[component % 3].reshape(-1)[ix] * w).sum(axis=-1)
        ex, ey, ez = [sample(new.E, k) for k in range(3)]
        hx, hy, hz = [(.5 * (sample(new.H, k) + sample(old.H, k))) for k in range(3, 6)]
        return jnp.stack((-c*ex-s*ey, ez, -c*hx-s*hy, hz), axis=1)
    return read


def instrument(solver, observer):
    """Attach a sample output to the exact archived function without editing the archive."""
    if sha(solver.__file__) != SOLVER:
        raise ValueError("Different calibrated stepper")
    source = inspect.getsource(solver.stage)
    edits = {
        "return following,(jnp.stack(result),probes)":
            "return following,(jnp.stack(result),probes,observe(new,old))",
        "traces=[];probes=[];": "cuts=[];traces=[];probes=[];",
        "state,(signal,probe)=": "state,(signal,probe,cut)=",
        "ready((state,signal,probe))": "ready((state,signal,probe,cut))",
        "traces.append(signal_np);": "cuts.append(np.asarray(cut));traces.append(signal_np);",
        "raw.update(time_um_c=": "raw.update(cuts=np.concatenate(cuts),time_um_c=",
    }
    for before, after in edits.items():
        if source.count(before) != 1:
            raise ValueError("Unrecognized sample contract")
        source = source.replace(before, after)
    context = dict(vars(solver), observe=observer)
    exec(compile(source, "<registered vector observer>", "exec"), context)
    return context["stage"]


def identity(parent):
    return dict(protocol=sha(PROTOCOL), observer=sha(__file__),
                certificate=sha(parent/"certificate.json"), frozen=sha(parent/"frozen/vertical-manifest.json"))


def acquire(parent, dest, mesh, role, reserve):
    from scripts import calibrate_loaded_ring3d as solver
    from scripts.loaded_ring_x_registration import read, key, SOURCE_KEYS
    from scripts.ring_stage_provenance import fingerprint
    from scripts.reciprocal_ring_wall import fresh_admission, worker_hashes
    import importlib.metadata as metadata

    started = time.monotonic()
    frozen = parent/"frozen"
    if solver.ROOT != frozen:
        raise RuntimeError("Wrong solver tree")
    original, path = read(parent, key(mesh, role))
    lower, ref = read(parent, key(mesh, "bottom-reference"))
    g = original["config"]["geometry"]
    grid = surfaces(g)
    runtime = solver._ports_runtime("gpu")
    target = runtime[-1]
    if target.platform != "gpu" or "NVIDIA" not in target.device_kind:
        raise RuntimeError("Explicit NVIDIA device required")
    versions = {k: metadata.version(k) for k in ("jax","jaxlib","fdtdx","scipy","numpy","tidy3d")}
    worker, verified = fingerprint(frozen, runtime, versions)
    if not verified:
        raise ValueError("Installation could not be identified")
    worker["source_files"].update(worker_hashes(frozen))
    admitted = fresh_admission(frozen, g, target, worker)
    if admitted["available_at_launch_mib"] < reserve:
        raise MemoryError("Insufficient free memory for vector observer and graphics reserve")
    with np.load(ref) as source:
        launch = {k: source[k] for k in SOURCE_KEYS}
    run = instrument(solver, make_observer(grid, g, runtime[1]))
    fields, info = run(runtime, g, 180., role == "bottom-reference", launch)
    perf = info["performance"]
    if perf["platform"] != "gpu" or not perf["cuda_event_elapsed_seconds"] > 0:
        raise RuntimeError("Missing actual CUDA timing")
    if info["material_sha256"] != original["native"]["material_sha256"]:
        raise ValueError("Material changed")
    if role == "plus-half":
        if info["reciprocal_operator"]["links_sha256"] != original["native"]["reciprocal_operator"]["links_sha256"]:
            raise ValueError("Curved links changed")
    if any(not np.array_equal(fields[k], launch[k]) for k in SOURCE_KEYS):
        raise ValueError("Source or offsets changed")
    errors = {}
    with np.load(path) as old:
        n = min(len(fields["time_um_c"]), len(old["time_um_c"]))
        if not np.array_equal(fields["time_um_c"][:n], old["time_um_c"][:n]):
            raise ValueError("Native sample clock changed")
        for name in ("projections", "ring_Hz"):
            current = fields[name][:n].astype(float)
            expected = old[name][:n].astype(float)
            errors[name] = float(np.linalg.norm(current-expected)/np.linalg.norm(expected))
    from scripts.curved_ring_coupler import tempfile_file
    raw = dest.with_suffix(".npz")
    with tempfile_file(raw, "wb") as stream:
        np.savez_compressed(stream, **grid, **fields)
    receipt = dict(mesh=mesh, role=role, identity=identity(parent), versions=versions,
                   baseline_sha256=sha(path), launch_sha256=sha(ref), source=lower["source_and_offsets_sha256"],
                   performance=perf, material_sha256=info["material_sha256"],
                   links_sha256=info.get("reciprocal_operator", {}).get("links_sha256"),
                   peak_buffers_bytes=(target.memory_stats() or {}).get("peak_bytes_in_use"),
                   prefix_relative_l2=errors, prefix_samples=n, admitted=admitted, observer_reserve_mib=reserve,
                   through_export_s=time.monotonic()-started, fields_sha256=sha(raw))
    with tempfile_file(dest, "w") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
    if max(errors.values()) > 1e-4:
        raise ValueError("Observer prefix differs from the registered four-port record")
    print(perf["steps"], perf["cuda_event_elapsed_seconds"], errors, flush=True)


def campaign(data):
    from scripts.calibrate_layout_ports3d import gpu_lock_path
    from scripts.replay_registered_ring import bind_tree, certificate
    from scripts.run_ring_direction_campaign import observed_run

    data.mkdir(parents=True, exist_ok=True)
    peaks = []
    with gpu_lock_path().open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for mesh in (24, 28):
            parent = ROOT/f"datasets/ring-matched-r{mesh}"
            frozen = parent/"frozen"
            cert = certificate(mesh, "matched")
            bind_tree(parent, cert)
            if cert != json.loads((parent/"certificate.json").read_bytes()):
                raise ValueError("Unregistered material certificate")
            # The observer returns only small chunks to the host. R28 also has
            # to clear the scaled live r24 high-water mark with the observer on.
            reserve = 9062.069 if mesh == 24 else 2048 + 1.4*max(peaks)*9752832/6250272
            for role in ("bottom-reference", "plus-half"):
                dest = data/f"r{mesh}-{role}.json"
                if not dest.exists():
                    if dest.with_suffix(".npz").exists():
                        raise RuntimeError("Unpaired native fields, preserve for inspection")
                    env = dict(os.environ, PYTHONPATH=str(frozen), PYTHONDONTWRITEBYTECODE="1",
                               XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
                               OMP_NUM_THREADS="1", ISOPHOTONIX_RING_LINK_DIRECTORY=str(parent/"wall"),
                               PHOTONICS_RING_MEMORY_PLAN=str(parent/"fresh-memory.json"))
                    env.pop("JAX_PLATFORMS", None)
                    cmd = [sys.executable, str(Path(__file__).resolve()), str(data),
                           "--worker", str(mesh), role, str(reserve)]
                    log = data/f"{dest.stem}-{time.time_ns()}.log"
                    print("Starting", dest.stem, flush=True)
                    with log.open("x") as stream:
                        observed_run(cmd, frozen, env, stream, log.with_suffix(".telemetry.json"), dest)
                row = json.loads(dest.read_bytes())
                if (row["identity"] != identity(parent) or row["fields_sha256"] != sha(dest.with_suffix(".npz"))
                        or max(row["prefix_relative_l2"].values()) > 1e-4):
                    raise ValueError("Unverified directional fields")
                reports = [json.loads(p.read_bytes()) for p in data.glob(dest.stem+"-*.telemetry.json")]
                report, = (v for v in reports if v["stage_sha256"] == sha(dest))
                used = [sample[1] for sample in report["samples"]]
                peaks.append(max(max(used)-used[0], (row["peak_buffers_bytes"] or 0)/2**20))
                print(dest.stem, row["performance"]["cuda_event_elapsed_seconds"], report["wall_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--worker", nargs=3, metavar=("MESH", "ROLE", "RESERVE"))
    args = parser.parse_args()
    if args.worker:
        res, stage, floor = args.worker
        acquire(ROOT/f"datasets/ring-matched-r{res}", args.data/f"r{res}-{stage}.json",
                int(res), stage, float(floor))
    else:
        campaign(args.data.resolve())
