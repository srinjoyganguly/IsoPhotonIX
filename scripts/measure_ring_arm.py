"""Acquire a fresh upstream triplet and measure both sides of a CPML displacement."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

if __package__:
    from scripts import measure_ring_junction as junction
else:
    import measure_ring_junction as junction

obs, bend, ROOT = junction.obs, junction.bend, junction.ROOT
PROTOCOL = ROOT/"docs/verification/ring-arm-protocol.json"
ROLES = ("straight", "open", "loaded", "long-straight", "long-open")
SITES = (0, 180, 202.5)
DURATION = 120.


def identity(parent):
    return dict(junction=junction.identity(parent), protocol=obs.sha(PROTOCOL), driver=obs.sha(__file__))


def geometry(main, role):
    if role not in ROLES:
        raise ValueError("Unknown arm stage")
    g = junction.geometry(main, "forward")
    nx, ny, nz = g["shape"]
    extra = 3*g["resolution"]//4 if role.startswith("long-") else 0
    return dict(g, shape=[nx, ny+extra, nz])


def receivers(main, role):
    g = geometry(main, role)
    m = g["resolution"]
    grid = bend.aperture(main, "loaded")
    radial = main["radius_um"] - grid["u_um"]
    centre = np.array(main["shape"])/2
    edge = centre[1] - g["pml"]
    theta, xyz = [], []
    def add(angle, x, y):
        xyz.append(centre + np.stack(np.broadcast_arrays(x[:,None], y[:,None], grid["z_um"]*m), axis=-1))
        theta.append(angle)
    for location in SITES:
        for a in np.deg2rad(location + np.array([-2.,0.,2.])):
            add(a, .5+m*np.cos(a)*radial, m*np.sin(a)*radial)
    distances = [edge-1.25*m, edge-.25*m]
    if role.startswith("long-"):
        distances.append(edge+.5*m)
    for y in distances:
        for sign in (1,-1):
            add(0. if sign==1 else np.pi, .5+sign*m*radial, np.full_like(radial,y))
    grid.update(theta=np.array(theta+[-np.pi/2]), xyz_grid=np.array(xyz+[grid["xyz_grid"][-1]]))
    for off in obs.OFFSETS:
        indices, w = obs.stencil(grid["xyz_grid"], g["shape"], off)
        if w.min()<0 or w.max()>1 or not np.allclose(w.sum(-1),1,atol=2e-7,rtol=0):
            raise ValueError("Invalid staggered weights")
        for i, n in zip(np.unravel_index(indices[w>0],g["shape"]),g["shape"],strict=True):
            if i.min()<g["pml"] or i.max()>=n-g["pml"]:
                raise ValueError("CPML overlap")
    return grid


def extend(a, cells):
    if not np.array_equal(a[:,:,-1],a[:,:,-2]):
        raise ValueError("Nonuniform arm termination")
    return np.pad(a, ((0,0),(0,0),(0,cells),(0,0)), mode="edge") if cells else a


def install(solver, main, g, native, role):
    """Install only inside the isolated worker. Build certified material before padding."""
    from scripts import ring_wall_tensor as wall, native_ring_matched_wall as matched
    base = geometry(main,"open")
    if role.endswith("open"):
        junction.patch(solver,main,base,native)
    build, certify = wall.wall_inverse, matched.certified_links
    extra = g["shape"][1]-main["shape"][1]
    def material(spec, ref, *args):
        if spec!=g or ref!=role.endswith("straight"):
            raise ValueError("Inconsistent stage")
        inv = build(base,ref,*args)
        if role.endswith("open"):
            prior = ROOT/f"datasets/ring-junction/r{g['resolution']}-forward.json"
            if solver.fingerprint(inv)!=json.loads(prior.read_bytes())["material_sha256"]:
                raise ValueError("Changed parent material")
        return extend(inv,extra)
    def operator(spec, inv, *args):
        links, info = certify(base,inv[:,:,:main["shape"][1]],*args)
        if np.any(links[:,:,-1]):
            raise ValueError("Curved link at termination")
        return extend(links,extra), info
    wall.wall_inverse, matched.certified_links = material, operator

def worker(data,m,role,reserve,dry):
    from scripts import calibrate_loaded_ring3d as solver, ring_wall_tensor as wall
    from scripts.loaded_ring_x_registration import SOURCE_KEYS
    from scripts.ring_stage_provenance import fingerprint
    from scripts.reciprocal_ring_wall import fresh_admission,worker_hashes
    from scripts.curved_ring_coupler import tempfile_file
    started = time.monotonic()
    parent = ROOT/f"datasets/ring-matched-r{m}"
    if solver.ROOT!=parent/"frozen":
        raise ValueError("Unregistered numerical tree")
    loaded,_,path,_,main = bend.prepare(parent,m,"loaded")
    g, grid = geometry(main,role), receivers(main,role)
    straight = role.endswith("straight")
    install(solver, main, g, loaded["native"], role)
    stage = bend.shortened(obs.instrument(solver,None))
    with np.load(path) as f:
        launch = {k:f[k] for k in SOURCE_KEYS}
        section = f["permittivity_cross_section"]
    if dry:
        inv = wall.wall_inverse(g,straight,solver.disk_fractions,solver.lateral_fraction,solver.permittivity)
        for x in (g["source_x"],*(p[0] for p in g["ports"])):
            _,y,z = g["ports"][0]
            a = 2*g["half_ap"]
            np.testing.assert_array_equal(1/inv[[0,4,8],x,y:y+a,z:z+a],section[:,y:y+a,z:z+a])
            if np.any(inv[[1,3],x]):
                raise ValueError("Curved launch plane")
        if not straight:
            from scripts.native_ring_matched_wall import certified_links
            links,_ = certified_links(g,inv,solver.disk_fractions,solver.lateral_fraction,solver.fingerprint)
            if list(links.shape)!=[4,*g["shape"]]:
                raise ValueError("Wrong link lattice")
        print(m,role,grid["xyz_grid"].shape,solver.fingerprint(inv),flush=True)
        return
    runtime = solver._ports_runtime("gpu")
    jax,jnp,_,target = runtime
    if target.platform!="gpu" or "NVIDIA" not in target.device_kind:
        raise RuntimeError("Explicit NVIDIA required")
    test = (jax.device_put(np.arange(4),target)**2).block_until_ready()
    if test.device!=target or int(test.sum())!=14:
        raise RuntimeError("CUDA preflight failed")
    versions = {k:importlib.metadata.version(k) for k in ("jax","jaxlib","fdtdx","numpy","scipy","tidy3d")}
    desc,verified = fingerprint(solver.ROOT,runtime,versions)
    if not verified or versions["fdtdx"]!="0.6.2":
        raise ValueError("Unverified numerical installation")
    desc["source_files"].update(worker_hashes(solver.ROOT))
    admission = fresh_admission(solver.ROOT,g,target,desc)
    if admission["available_at_launch_mib"]<reserve:
        raise MemoryError("Observer reserve not met")
    stage.__globals__["observe"] = obs.make_observer(grid,g,jnp)
    raw,meta = stage(runtime,g,DURATION,straight,launch)
    for k,v in launch.items():
        np.testing.assert_array_equal(raw[k],v)
    p = meta["performance"]
    if (p["platform"]!="gpu" or p["cuda_event_elapsed_seconds"]<=0 or
            not raw["cuts"].size or not np.all(np.any(raw["cuts"],axis=(0,2,3,4)))):
        raise ValueError("Invalid directional measurement")
    dest = data/f"r{m}-{role}.json"
    with tempfile_file(dest.with_suffix(".npz"),"wb") as stream:
        np.savez_compressed(stream,**grid,**raw)
    source = {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in launch.items()}
    rec = dict(mesh=m,role=role,identity=identity(parent),geometry=g,versions=versions,
               source=source,launch_sha256=obs.sha(path),fields_sha256=obs.sha(dest.with_suffix(".npz")),
               material_sha256=meta["material_sha256"],operator=meta.get("reciprocal_operator"),
               performance=p,admission=admission,reserve_mib=reserve,
               peak_bytes=(target.memory_stats() or {}).get("peak_bytes_in_use"),
               through_export_seconds=time.monotonic()-started)
    with tempfile_file(dest,"w") as stream:
        json.dump(rec,stream,allow_nan=False)
    print(m,role,p["steps"],p["cuda_event_elapsed_seconds"],flush=True)


def validate(data,m,role):
    parent = ROOT/f"datasets/ring-matched-r{m}"
    path = data/f"r{m}-{role}.json"
    rec = json.loads(path.read_bytes())
    main = bend.prepare(parent,m,"loaded")[-1]
    expected = identity(parent)
    if (rec["identity"]!=expected or rec["mesh"]!=m or rec["role"]!=role
            or rec["geometry"]!=geometry(main,role) or rec["fields_sha256"]!=obs.sha(path.with_suffix(".npz"))):
        raise ValueError("Different stage or fields")
    with np.load(path.with_suffix(".npz")) as raw:
        for k,v in receivers(main,role).items():
            np.testing.assert_array_equal(raw[k],v)
        for k,h in rec["source"].items():
            if hashlib.sha256(raw[k].tobytes()).hexdigest()!=h:
                raise ValueError("Changed source")
    if rec["launch_sha256"]!=obs.sha(bend.prepare(parent,m,"loaded")[2]):
        raise ValueError("Changed launch")
    return rec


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
            reserve = 2048+1.4*max(peaks)*(1+.75*m/geometry(bend.prepare(parent,m,"loaded")[-1],"open")["shape"][1])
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
                validate(data,m,role)
                print(dest.stem,rec["performance"]["cuda_event_elapsed_seconds"],flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("data",type=Path)
    arg.add_argument("--worker",nargs=3)
    arg.add_argument("--dry",action="store_true")
    args=arg.parse_args()
    if args.worker:
        m,role,reserve=args.worker
        worker(args.data,int(m),role,float(reserve),args.dry)
    else:
        campaign(args.data.resolve(),args.dry)
