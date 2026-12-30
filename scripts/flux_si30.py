"""Serial matched passive cavity acquisitions with signed outward fluxes.

First run -m scripts.flux_si30 ROOT 8 --bus for the exact checkpoint test.
Run ROOT {24,32} [--bus] next. To continue, pass the printed checkpoint path
with --resume. Use distinct directories for independent attempts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

from scripts import measure_ring_decay as old


PLAN = old.PLAN.with_name("flux-si30-protocol.json")
LIBRARY = "3184e468d7aac50faf34a927ca351a442093601d1fbbb3e46d1bd5413ed483c4"


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def preflight():
    import meep as mp
    plan = sha(PLAN)
    if (plan!="531b6cafaab7bee87c824ace21d34c8855c40ab3f8d544354c52f81734fc525a"
            or os.environ.get("CUDA_VISIBLE_DEVICES")!="" or len(os.sched_getaffinity(0))!=1
            or mp.__version__!="1.35.0" or mp.count_processors()!=1 or mp.is_single_precision()
            or sha(mp._meep.__file__)!=LIBRARY):
        raise RuntimeError("Require registered PyMeep 1.35.0 double, one CPU and hidden GPU")
    return dict(protocol=plan,worker=sha(__file__),library=LIBRARY,version=mp.__version__)


def build(r,bus):
    import meep as mp
    v = mp.Vector3
    hi,lo = mp.Medium(index=3.48),mp.Medium(index=1.44)
    geom = [mp.Cylinder(radius=1.5,height=.25,material=hi),mp.Cylinder(radius=1,height=.25,material=lo)]
    if bus:
        geom.append(mp.Block(center=v(0,-1.875),size=v(mp.inf,.5,.25),material=hi))
    drive = mp.GaussianSource(1/1.55,fwidth=.05,cutoff=4)
    sim = mp.Simulation(cell_size=v(5.5,6.5,3),resolution=r,default_material=lo,geometry=geom,
        boundary_layers=[mp.PML(.75)],Courant=.5,symmetries=[mp.Mirror(mp.X),mp.Mirror(mp.Z)],
        sources=[mp.Source(drive,component=mp.Ey,center=v(0,1.25))])
    sim.init_sim()
    if sim.fields.last_source_time()!=160 or sim.fields.dt!=.5/r:
        raise ValueError("Unexpected clock")
    return sim


def row(sim):
    import meep as mp
    v = mp.Vector3
    sample = sim.get_field_point
    a = [sim.meep_time()-160,sample(mp.Ey,v(0,1.25)).real,
         sample(mp.Ey,v(0,-1.25)).real,sample(mp.Ex,v(1.25,0)).real]
    size = np.array([4.,5.,1.5])
    sim.fields.synchronize_magnetic_fields()
    try:
        a.append(sim.field_energy_in_box(center=v(),size=v(*size)))
        for j,dir_ in enumerate((mp.X,mp.Y,mp.Z)):
            for sign in (-1,1):
                axis = np.eye(3)[j]
                a.append(sign*sim.flux_in_box(dir_,center=v(*(sign*axis*size/2)),size=v(*(size*(1-axis)))))
        for sign in (-1,1):
            a.append(sign*sim.flux_in_box(mp.X,center=v(2*sign,-1.875),size=v(0,1.25,1.5)))
    finally:
        sim.fields.restore_magnetic_fields()
    if not np.all(np.isfinite(a)):
        raise ArithmeticError("Non-finite observation")
    return a


def write(path,data):
    with path.open("x") as f:
        json.dump(data,f,allow_nan=False)


def checkpoint(path,sim,meta,rows):
    path.mkdir()
    sim.dump_fields(str(path/"fields.h5"))
    np.save(path/"trace.npy",np.asarray(rows))
    d = dict(meta,step=sim.timestep(),last=row(sim),files={name:sha(path/name)
             for name in ("fields.h5","trace.npy")})
    write(path/"state.json",d)
    print(path,sim.meep_time(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    return d


def restore(path,sim,meta):
    d = json.loads((path/"state.json").read_bytes())
    if (any(d[k]!=v for k,v in meta.items()) or
            any(sha(path/k)!=d["files"][k] for k in ("fields.h5","trace.npy"))):
        raise ValueError("Different native checkpoint")
    sim.load_fields(str(path/"fields.h5"))
    if sim.timestep()!=d["step"] or row(sim)!=d["last"]:
        raise ValueError("Checkpoint observation changed")
    return np.load(path/"trace.npy",allow_pickle=False).tolist()


def pilot(root,meta):
    path = root/"pilot"
    sim = build(8,True)
    for _ in range(640):
        sim.fields.step()
    checkpoint(path,sim,meta,[])
    def observe(s):
        trace = []
        for i in range(32):
            s.fields.step()
            if i%2:
                trace.append(row(s))
        return np.array(trace)
    a = observe(sim)
    sim.reset_meep()
    clone = build(8,True)
    restore(path,clone,meta)
    b = observe(clone)
    np.savez(path/"control.npz",unbroken=a,resumed=b)
    np.testing.assert_array_equal(a,b)
    write(path/"verified.json",dict(meta,control=sha(path/"control.npz")))


def measure(root,r,bus,resume):
    identity = preflight()
    if r==8:
        if not bus or resume:
            raise ValueError("Use r8 with bus for pilot only")
        return pilot(root,identity)
    path = root/"pilot"
    if json.loads((path/"verified.json").read_bytes())!=dict(identity,control=sha(path/"control.npz")):
        raise ValueError("No matching restart check")
    folder = root/f"r{r}-{'loaded' if bus else 'isolated'}"
    folder.mkdir(exist_ok=bool(resume))
    meta = dict(identity,r=r,bus=bus)
    start = time.perf_counter()
    sim = build(r,bus)
    rows = restore(resume,sim,meta) if resume else []
    while sim.meep_time()<320.25:
        sim.fields.step()
        t = sim.timestep()
        if t%(r//4)==0 and sim.meep_time()>=160:
            rows.append(row(sim))
        if t%(80*r)==0 and sim.meep_time()<320:
            checkpoint(folder/str(t),sim,meta,rows)
    a = np.asarray(rows)
    if a.shape!=(1283,13) or not np.array_equal(a[:,0],np.arange(1283)/8) or not np.all(a[:,4]>0):
        raise ValueError("Incomplete flux trace")
    raw = folder/"samples.npy"
    with raw.open("xb") as f:
        np.save(f,a)
    result = dict(meta,samples=sha(raw),pilot=sha(path/"verified.json"),steps=sim.timestep(),
                  resume=sha(resume/"state.json") if resume else None,cpu=sorted(os.sched_getaffinity(0)),
                  elapsed=time.perf_counter()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(folder/"run.json",result)
    print(result,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("mesh",type=int,choices=(8,24,32))
    p.add_argument("--bus",action="store_true")
    p.add_argument("--resume",type=Path)
    args = p.parse_args()
    measure(args.root,args.mesh,args.bus,args.resume)
