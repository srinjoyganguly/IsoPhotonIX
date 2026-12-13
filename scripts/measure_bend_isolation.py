"""Short-pulse, isolated semicircle and loaded-ring GPU measurements."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

if __package__:
    from scripts import measure_ring_directional_cuts as obs
else:
    # GPU children use the frozen solver's scripts package. Load the observer beside us.
    import measure_ring_directional_cuts as obs

ROOT = obs.ROOT
PROTOCOL = ROOT / "docs/verification/bend-isolation-protocol.json"
ROLES = ("ccw", "cw", "straight", "loaded")
WIDTH = .28


def experiment_id(parent):
    return dict(registered=obs.identity(parent), protocol=obs.sha(PROTOCOL),
                acquisition=obs.sha(__file__))


FIRST_DRIVER = "3e2314c7394e026697b3df9d8581012619afc76bf4b4f1768c67c26427b4b2f7"


def valid_stage(rec, parent, m, role, raw, main):
    """Allow only verified first-run non-CW data across the receiver fix."""
    identity = experiment_id(parent)
    if role != "cw" and rec["identity"]["acquisition"] == FIRST_DRIVER:
        identity["acquisition"] = FIRST_DRIVER
    if (rec["identity"]!=identity or rec["mesh"]!=m or rec["role"]!=role
            or rec["fields_sha256"]!=obs.sha(raw)):
        raise ValueError("Unverified measurement")
    target = aperture(main,role)
    with np.load(raw, allow_pickle=False) as f:
        for name, v in target.items():
            if name in ("xyz_grid","u_um"):
                np.testing.assert_allclose(f[name],v,atol=1e-13,rtol=0)
            else:
                np.testing.assert_array_equal(f[name],v)
        # A translated lead can round a coordinate by a fraction of an ulp.
        # The actual staggered lattice nodes and float32 weights must be identical.
        for off in obs.OFFSETS:
            for observed, expected in zip(obs.stencil(f["xyz_grid"],main["shape"],off),
                                          obs.stencil(target["xyz_grid"],main["shape"],off),strict=True):
                np.testing.assert_array_equal(observed,expected)


def geometry(original, role):
    """Translate the straight input by a whole number of lateral cells."""
    if role not in ROLES:
        raise ValueError(role)
    g = dict(original, pulse_end_um_c=12/WIDTH)
    if role in ("straight", "loaded"):
        return g
    m = g["resolution"]
    if (m not in (24, 28) or g["ring_x_shift_cells"] != .5
            or g["vertical_center_shift_cells"] != .5 or any(n % 2 for n in g["shape"])
            or not np.isclose(g["bus_y_um"]-g["radius_um"], .5)):
        raise ValueError("Unregistered tangent displacement or seam")
    ports = [[x,y+offset,z] for (x,y,z), offset in zip(
        original["ports"][::2], (m//2, -m//2), strict=True)]
    if role == "cw":
        ports.reverse()
    return dict(g, ports=ports, bus_y_um=g["radius_um"])


def tangent_material(full, flat, g, links, offsets):
    """Join the right half of the actual device to two straight tangent leads.

    Ex centres intersect x=0 at i=nx/2. Ey and Ez cells end exactly there.
    At that seam the Ex normal is along y. Mix the two half areas in epsilon.
    """
    m = g["resolution"]
    nx, ny, _ = g["shape"]
    mid = nx//2
    y = np.arange(ny)-ny//2
    limit = g["radius_um"]+g["width_um"]/2+g["edge_gap_um"]/2
    outer = abs(y/m) > limit
    if g["edge_gap_um"]*m < 2:
        raise ValueError("Insufficient clearance for cutting the bus")
    background = flat[:,0,ny//2,:].copy()
    full[:,:,outer,:] = background[:,None,None,:]
    # Before the join, the right half must contain exactly the registered wall.
    if np.any(links[:,:,outer,:]):
        raise ValueError("Cut would truncate a curved link")
    full[:,:mid] = flat[:,:mid]
    full[0,mid] = 2/(1/full[0,mid] + 1/flat[0,mid])
    full[1,mid] = 0
    full[3:,mid] = flat[3:,mid]
    links[:,:mid] = 0
    # The seam Ex has no links to the flat Ey on the left. Recheck all
    # retained edge-pair determinants, including its right neighbours.
    lower = 1/g["silicon_index"]**2
    upper = 1/g["top_index"]**2
    worst = 0.
    largest = 0.
    for j,(sx,sy) in enumerate(offsets):
        if sx == 0:
            links[j,mid] = 0
        ix,iy,iz = np.nonzero(links[j])
        if not len(ix) or np.any(ix+sx >= nx) or np.any(iy+sy < 0):
            raise ValueError("Invalid isolated link support")
        a = full[0,ix,iy,iz].astype(float)
        b = full[4,ix+sx,iy+sy,iz].astype(float)
        bound = np.minimum((a-lower)*(b-lower), (upper-a)*(upper-b))
        # Only the Ex row cut by x=0 has a changed diagonal with a nonzero
        # curved neighbour. Reapply the original pair limit at that join.
        seam = ix == mid
        region = (j, ix[seam], iy[seam], iz[seam])
        old = links[region]
        cap = np.sqrt(np.maximum(0.,bound[seam]))/4
        links[region] = np.clip(old,-cap,cap)
        largest = max(largest, float(np.max(abs(old-links[region]), initial=0)))
        worst = min(worst, float(np.min(bound-(4*links[j,ix,iy,iz].astype(float))**2)))
    if worst < -2e-7:
        raise ValueError("An isolated link violates the energy bound")
    if np.any(full[[1,3], :mid]) or np.any(links[:,:mid]):
        raise ValueError("Anisotropic tangent")
    return worst, largest


def bend_patch(solver, original, g, native, recorded):
    from scripts import ring_wall_tensor as wall
    from scripts import native_ring_matched_wall as matched
    from scripts.reciprocal_ring_wall import OFFSETS
    build = wall.wall_inverse
    cached = matched.certified_links
    storage = {}

    def material(spec, ref, disks, strips, eps):
        if ref or spec != g:
            raise ValueError("Invalid semicircle call")
        inv = build(original, False, disks, strips, eps)
        if solver.fingerprint(inv) != native["material_sha256"]:
            raise ValueError("Changed loaded-ring wall")
        links, _ = cached(original, inv, disks, strips, solver.fingerprint)
        if solver.fingerprint(links) != native["reciprocal_operator"]["links_sha256"]:
            raise ValueError("Changed loaded-ring links")
        flat = build(g, True, disks, strips, eps)
        n = g["shape"][0]//2
        before = solver.fingerprint(links[:, n+1:])
        worst, largest = tangent_material(inv, flat, g, links, OFFSETS)
        if solver.fingerprint(links[:, n+1:]) != before:
            raise ValueError("Right-hand links changed")
        recorded.update(min_pair_margin=worst, seam_max_adjustment=largest, east_link_sha256=before,
                        lead_sha256=solver.fingerprint(flat[:,g["source_x"]]),
                        parent_inverse_sha256=native["material_sha256"],
                        parent_links_sha256=native["reciprocal_operator"]["links_sha256"])
        storage.update(links=links, digest=solver.fingerprint(inv))
        return inv

    def isolated(spec, inv, disks, strips, fingerprint):
        if spec != g or fingerprint(inv) != storage["digest"]:
            raise ValueError("Isolated material changed")
        return storage.pop("links"), dict(recorded)

    wall.wall_inverse = material
    matched.certified_links = isolated


def shortened(stage):
    """Specialize the frozen function's single angular-bandwidth literal."""
    code = stage.__code__
    if code.co_consts.count(.14) != 1:
        raise ValueError("Unrecognized Gaussian profile")
    stage.__code__ = code.replace(co_consts=tuple(
        WIDTH if c == .14 else c for c in code.co_consts))
    return stage


def aperture(g, role):
    if not np.isclose(g["bus_y_um"], 3.6) or g["ports"][0][1] >= g["shape"][1]//2:
        raise ValueError("Anchor the receiver on the original lower-bus lattice")
    full = obs.surfaces(g)
    if min(len(full["ui"]),len(full["zi"])) < g["resolution"]:
        raise ValueError("Empty or truncated receiver")
    if role in ("ccw", "cw"):
        # The isolated bend exists on the east only, away from its two joins.
        for k in ("xyz_grid", "theta"):
            full[k] = full[k][3:12]
    return full

def prepare(parent, m, role):
    from scripts.loaded_ring_x_registration import read, key
    loaded, _ = read(parent, key(m, "plus-half"))
    source = "top-reference" if role == "cw" else "bottom-reference"
    launch, path = read(parent, key(m, source))
    main = loaded["config"]["geometry"]
    return loaded, launch, path, geometry(main, role), main


def acquire(data, m, role, reserve, dry=False):
    from scripts import calibrate_loaded_ring3d as solver
    from scripts import ring_wall_tensor as wall
    from scripts.loaded_ring_x_registration import SOURCE_KEYS
    from scripts.ring_stage_provenance import fingerprint
    from scripts.reciprocal_ring_wall import fresh_admission, worker_hashes
    parent = ROOT/f"datasets/ring-matched-r{m}"
    frozen = parent/"frozen"
    if solver.ROOT != frozen:
        raise ValueError("Unexpected native tree")
    started = time.monotonic()
    loaded, ref, path, g, main = prepare(parent,m,role)
    info = {}
    if role in ("ccw","cw"):
        bend_patch(solver, main, g, loaded["native"], info)
    grid = aperture(main,role)
    stage = shortened(obs.instrument(solver, obs.make_observer(grid,g,np) if dry else None))
    with np.load(path) as z:
        launch = {k:z[k] for k in SOURCE_KEYS}
        section = z["permittivity_cross_section"]
    if dry:
        inv = wall.wall_inverse(g, role == "straight", solver.disk_fractions,
                                solver.lateral_fraction, solver.permittivity)
        x,y,z = g["ports"][0]
        a = 2*g["half_ap"]
        cut = 1/inv[[0,4,8], x, y:y+a, z:z+a]
        yy = ref["config"]["geometry"]["ports"][0][1]
        np.testing.assert_array_equal(cut, section[:, yy:yy+a,z:z+a])
        print(m, role, solver.fingerprint(inv), info.get("min_pair_margin"))
        return
    runtime = solver._ports_runtime("gpu")
    target = runtime[-1]
    if target.platform != "gpu" or "NVIDIA" not in target.device_kind:
        raise RuntimeError("NVIDIA required")
    versions = {k:importlib.metadata.version(k) for k in ("jax","jaxlib","fdtdx","numpy","scipy","tidy3d")}
    worker, verified = fingerprint(frozen,runtime,versions)
    if not verified:
        raise ValueError("Unidentified solver")
    worker["source_files"].update(worker_hashes(frozen))
    admission = fresh_admission(frozen, g, target, worker)
    if admission["available_at_launch_mib"] < reserve:
        raise MemoryError("Insufficient memory headroom")
    stage.__globals__["observe"] = obs.make_observer(grid,g,runtime[1])
    duration = 125. if role in ("ccw","cw") else 158.
    raw, meta = stage(runtime,g,duration,role == "straight",launch)
    p = meta["performance"]
    if p["platform"]!="gpu" or p["cuda_event_elapsed_seconds"]<=0:
        raise RuntimeError("Unmeasured GPU run")
    for k in SOURCE_KEYS:
        np.testing.assert_array_equal(raw[k],launch[k])
    if role in ("straight","loaded"):
        baseline = ref if role == "straight" else loaded
        if meta["material_sha256"]!=baseline["native"]["material_sha256"]:
            raise ValueError("Original physical material changed")
        if role=="loaded" and meta["reciprocal_operator"]["links_sha256"]!=loaded["native"]["reciprocal_operator"]["links_sha256"]:
            raise ValueError("Loaded links changed")
    if raw["cuts"].size == 0 or not np.any(raw["cuts"]) or not np.isfinite(raw["cuts"]).all():
        raise ValueError("Nonfinite radial fields")
    from scripts.curved_ring_coupler import tempfile_file
    dest = data/f"r{m}-{role}.json"
    with tempfile_file(dest.with_suffix(".npz"),"wb") as f:
        np.savez_compressed(f,**grid,**raw)
    record=dict(role=role, mesh=m, geometry=g, identity=experiment_id(parent),
                versions=versions, launch_sha256=obs.sha(path), source=ref["source_and_offsets_sha256"],
                material_sha256=meta["material_sha256"], operator=meta.get("reciprocal_operator"),
                performance=p, cutoff_um_c=g["pulse_end_um_c"], angular_width=WIDTH,
                fields_sha256=obs.sha(dest.with_suffix(".npz")), admission=admission,
                reserved_mib=reserve, peak_bytes=(target.memory_stats() or {}).get("peak_bytes_in_use"),
                through_export_seconds=time.monotonic()-started)
    with tempfile_file(dest,"w") as f:
        json.dump(record,f,allow_nan=False)
    print(m,role,p["steps"],p["cuda_event_elapsed_seconds"],flush=True)


def campaign(data, dry=False):
    from scripts.calibrate_layout_ports3d import gpu_lock_path
    from scripts.replay_registered_ring import bind_tree, certificate
    from scripts.run_ring_direction_campaign import observed_run
    data.mkdir(parents=True, exist_ok=True)
    with gpu_lock_path().open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for m in (24,28):
            parent = ROOT/f"datasets/ring-matched-r{m}"
            frozen = parent/"frozen"
            cert = certificate(m,"matched")
            bind_tree(parent, cert)
            if cert != json.loads((parent/"certificate.json").read_bytes()):
                raise ValueError("Unregistered inputs")
            # Prior same-mesh full-ring acquisitions include all 25 observer planes.
            old = ROOT/"datasets/ring-directional-cuts"
            peaks = []
            for name in ("bottom-reference","plus-half"):
                base = old/f"r{m}-{name}.json"
                prior = json.loads(base.read_bytes())
                if prior["identity"]!=obs.identity(parent):
                    raise ValueError("Unregistered prior observer")
                telemetry, = (v for v in (json.loads(f.read_bytes()) for f in old.glob(base.stem+"-*.telemetry.json"))
                              if v["stage_sha256"]==obs.sha(base) and v["returncode"]==0)
                used = [a[1] for a in telemetry["samples"]]
                peaks.append(max(max(used)-used[0], (prior["peak_buffers_bytes"] or 0)/2**20))
            reserve = 2048+1.4*max(peaks)
            env = dict(os.environ, PYTHONPATH=str(frozen), PYTHONDONTWRITEBYTECODE="1",
                       XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
                       OMP_NUM_THREADS="1", ISOPHOTONIX_RING_LINK_DIRECTORY=str(parent/"wall"),
                       PHOTONICS_RING_MEMORY_PLAN=str(parent/"fresh-memory.json"))
            env.pop("JAX_PLATFORMS",None)
            for role in ROLES:
                dest = data/f"r{m}-{role}.json"
                cmd = [sys.executable,str(Path(__file__).resolve()),str(data),"--worker",str(m),role,str(reserve)]
                if dry:
                    import subprocess
                    subprocess.run(cmd+["--dry"],cwd=frozen,env=env,check=True)
                    continue
                if not dest.exists():
                    if dest.with_suffix(".npz").exists():
                        raise ValueError("Unpaired fields")
                    log = data/f"{dest.stem}-{time.time_ns()}.log"
                    print("Starting",dest.stem,flush=True)
                    with log.open("x") as f:
                        observed_run(cmd,frozen,env,f,log.with_suffix(".telemetry.json"),dest)
                rec = json.loads(dest.read_bytes())
                main = prepare(parent,m,role)[-1]
                valid_stage(rec,parent,m,role,dest.with_suffix(".npz"),main)
                print(dest.stem,rec["performance"]["cuda_event_elapsed_seconds"],flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("data",type=Path)
    arg.add_argument("--worker",nargs=3)
    arg.add_argument("--dry",action="store_true")
    args=arg.parse_args()
    if args.worker:
        m,role,reserve=args.worker
        acquire(args.data,int(m),role,float(reserve),args.dry)
    else:
        campaign(args.data.resolve(),args.dry)
