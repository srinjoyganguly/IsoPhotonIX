"""Single lower bus, open tangent arms and reciprocal lower-bus injections."""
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
    from scripts import measure_bend_isolation as bend
else:
    import measure_bend_isolation as bend

obs = bend.obs
ROOT = obs.ROOT
PROTOCOL = ROOT/"docs/verification/ring-junction-protocol.json"
ROLES = ("forward", "reverse-straight", "reverse")
SITES = (-45, 0, 180, 225)
DURATION = 94.


def identity(parent):
    return dict(registered=obs.identity(parent), protocol=obs.sha(PROTOCOL),
                acquisition=obs.sha(__file__), bend=obs.sha(bend.__file__))


def geometry(main, role):
    if (role not in ROLES or main["resolution"] not in (24,28)
            or main["ring_x_shift_cells"] != .5 or main["vertical_center_shift_cells"] != .5
            or any(n%2 for n in main["shape"])):
        raise ValueError("Unexpected launch or registration")
    g = dict(main, pulse_end_um_c=12/bend.WIDTH, ports=main["ports"][:2])
    if role != "forward":
        g.update(source_x=g["shape"][0]+1-g["source_x"], ports=g["ports"][::-1])
    return g


def receivers(main, role):
    grid = bend.aperture(main,"loaded")
    indices = [3*list(obs.ANGLES).index(s)+i for s in SITES for i in range(3)] + [-1]
    for key in ("theta","xyz_grid"):
        grid[key] = grid[key][indices]
    if role != "forward":
        grid["xyz_grid"][-1,...,0] -= 2*main["resolution"]
    for off in obs.OFFSETS:
        _, weights = obs.stencil(grid["xyz_grid"],main["shape"],off)
        if (weights.min()<0 or weights.max()>1 or
                not np.allclose(weights.sum(axis=-1),1,rtol=0,atol=2e-7)):
            raise ValueError("Invalid interpolation support")
    return grid


def terminate(inv, links, g, disk, offsets):
    """Ex and Ez straddle y=0. Ey is centred half a cell above or below it."""
    from scripts.ring_wall_tensor import in_plane_inverse
    nx, ny, nz = g["shape"]
    j = ny//2
    dx = 1/g["resolution"]
    r, a, b = g["radius_um"], g["width_um"]/2, g["height_um"]/2
    si, ox, air = (g[k]**2 for k in ("silicon_index","substrate_index","top_index"))
    inv[[1,3],:,j:] = 0
    for k in range(3):
        x = (np.arange(nx)-nx//2-.5*(k!=0))*dx
        z = (np.arange(nz)-nz//2-.5*(k!=2))*dx
        straight = np.clip((a+dx/2-abs(abs(x)-r))/dx,0,1)[:,None]
        slab = np.clip((b+dx/2-abs(z))/dx,0,1)
        below = np.clip((-b-z+dx/2)/dx,0,1)
        def material(fraction):
            if k==2:
                col = 1/(below/ox+slab/si+(1-below-slab)/air)
                bg = 1/(below/ox+(1-below)/air)
                return 1/np.float32(fraction*col+(1-fraction)*bg)
            return in_plane_inverse(fraction,1,0,slab,below,si,ox,air)[k*2]
        inv[k*4,:,j+(k!=1):] = material(straight)[:,None,:]
        if k!=1:
            ring = disk(x,np.zeros(1),dx,r+a)-disk(x,np.zeros(1),dx,r-a)
            inv[k*4,:,j] = material(.5*(straight+ring.clip(0,1)))
    # Every retained Ex-Ey link lies below the seam or joins its Ex to a lower Ey.
    worst = changed = 0.
    for idx,(sx,sy) in enumerate(offsets):
        link = links[idx]
        link[:,j-sy:] = 0
        ix,iy,iz = np.nonzero(link)
        if not len(ix) or max(ix+sx)>=nx or min(iy+sy)<0 or max(iy+sy)>=j:
            raise ValueError("Invalid curved support")
        u,v = inv[0,ix,iy,iz].astype(float), inv[4,ix+sx,iy+sy,iz].astype(float)
        bound = np.minimum((u-1/si)*(v-1/si),(1/air-u)*(1/air-v))
        seam = iy==j
        cap = np.sqrt(np.maximum(0,bound[seam]))/4
        old = link[ix[seam],j,iz[seam]]
        new = np.clip(old,-cap,cap)
        link[ix[seam],j,iz[seam]] = new
        changed = max(changed,float(np.max(abs(new-old),initial=0)))
        worst = min(worst,float(np.min(bound-(4*link[ix,iy,iz].astype(float))**2)))
    if worst < -2e-7:
        raise ValueError("Invalid pair margin")
    return dict(min_pair_margin=worst,seam_max_adjustment=changed)


def patch(solver, main, g, native):
    from scripts import ring_wall_tensor as wall, native_ring_matched_wall as matched
    from scripts.reciprocal_ring_wall import OFFSETS
    build, cached = wall.wall_inverse, matched.certified_links
    storage = {}
    def material(spec, ref, disk, strips, eps):
        if ref or spec!=g:
            raise ValueError("Wrong junction")
        inv = build(main,False,disk,strips,eps)
        links, _ = cached(main,inv,disk,strips,solver.fingerprint)
        if (solver.fingerprint(inv)!=native["material_sha256"] or
                solver.fingerprint(links)!=native["reciprocal_operator"]["links_sha256"]):
            raise ValueError("Parent changed")
        j = g["shape"][1]//2
        def lower():
            return [solver.fingerprint(a[:,:,:j]) for a in (inv,links)]
        before = lower()
        info = terminate(inv,links,g,disk,OFFSETS)
        if before!=lower():
            raise ValueError("Lower junction changed")
        storage.update(digest=solver.fingerprint(inv),links=links,info=dict(info,lower_sha256=before))
        return inv
    def operator(spec, inv, disk, strips, fingerprint):
        if spec!=g or fingerprint(inv)!=storage["digest"]:
            raise ValueError("Junction inverse changed")
        return storage.pop("links"), storage["info"]
    wall.wall_inverse = material
    matched.certified_links = operator


def positive_ey(electric, magnetic):
    """Avoid float32 sin(pi) leakage from a negative-real Ey eigensolver gauge."""
    e,h = np.asarray(electric),np.asarray(magnetic)
    anchor = complex(e[1,0,e.shape[2]//2,e.shape[3]//2])
    if not np.isfinite(anchor) or abs(anchor)<1e-9:
        raise ValueError("Missing Ey anchor")
    phase = anchor.conjugate()/abs(anchor)
    return (e*phase).real.copy(), (h*phase).real.copy(), phase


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
    straight = role=="reverse-straight"
    if not straight:
        patch(solver,main,g,loaded["native"])
    stage = bend.shortened(obs.instrument(solver,None))
    with np.load(path) as f:
        launch = {k:f[k] for k in SOURCE_KEYS}
        section = f["permittivity_cross_section"]
    if role!="forward":
        # Both native mode generation and TFSF must use -x. The archived
        # real transverse fields have zero longitudinal entries in this gauge.
        code = stage.__code__
        if code.co_consts.count("+")!=1 or any(np.any(launch[k][0]) for k in ("source_E","source_H")):
            raise ValueError("Unexpected frozen source")
        stage.__code__ = code.replace(co_consts=tuple("-" if v=="+" else v for v in code.co_consts))
        stage.__globals__["canonical_source_profile"] = positive_ey
        for k in ("source_H","source_offset_E","source_offset_H"):
            launch[k] = -launch[k]
    if dry:
        inv = wall.wall_inverse(g,straight,solver.disk_fractions,solver.lateral_fraction,solver.permittivity)
        for x in (g["source_x"],*(p[0] for p in g["ports"])):
            _,y,z = g["ports"][0]
            a = 2*g["half_ap"]
            np.testing.assert_array_equal(1/inv[[0,4,8],x,y:y+a,z:z+a],section[:,y:y+a,z:z+a])
            if np.any(inv[[1,3],x]):
                raise ValueError("Curved launch plane")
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
    # One pre-fix forward record. No reverse acquisition passed the original source check.
    if (m,role,obs.sha(path))==(24,"forward","9b1810887c12801bb23fe023466d21e7368355d6cf2d75357b2c8a2710e2e1e9"):
        expected["acquisition"]="7563d38d9ccb14231d5e140308b83ddbf92c139aded969424899abe0ab1dac07"
    if (rec["identity"]!=expected or rec["mesh"]!=m or rec["role"]!=role
            or rec["geometry"]!=geometry(main,role) or rec["fields_sha256"]!=obs.sha(path.with_suffix(".npz"))):
        raise ValueError("Different stage or fields")
    with np.load(path.with_suffix(".npz")) as raw:
        for k,v in receivers(main,role).items():
            np.testing.assert_array_equal(raw[k],v)
        for k,h in rec["source"].items():
            if hashlib.sha256(raw[k].tobytes()).hexdigest()!=h:
                raise ValueError("Changed source")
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
