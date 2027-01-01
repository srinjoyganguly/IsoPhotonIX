"""Move the cavity PML onset by half a micrometre while retaining the original monitors."""
import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from scripts import aperture_mat01 as a

f = a.f
PLAN = a.PLAN.with_name("clearance-mat01-plan.json")
PIN = "8dc2ba1a410268031cfad8d2a2af635d7b04efa2e1873cf81dee82b17ced288d"
X = (1.75,2.,2.25,2.5)


def stamp(bus,r):
    plan = json.loads(PLAN.read_bytes())
    if (f.sha(PLAN)!=PIN or f.sha(a.PLAN)!=a.PIN or plan["parent"]!=a.PIN
            or f.sha(f.__file__)!=plan["worker"]):
        raise ValueError("Acquisition changed")
    return dict(plan=PIN,source=f.sha(__file__),r=r,bus=bus,base=plan["worker"],
                library=f.LIBRARY,version="1.35.0",numpy=np.__version__)


def build(r,bus):
    import meep as mp
    v = mp.Vector3
    hi,lo = mp.Medium(index=3.48),mp.Medium(index=1.44)
    geom = [mp.Cylinder(radius=1.5,height=.25,material=hi),mp.Cylinder(radius=1,height=.25,material=lo)]
    if bus:
        geom.append(mp.Block(center=v(0,-1.875),size=v(mp.inf,.5,.25),material=hi))
    drive = mp.GaussianSource(1/1.55,fwidth=.05,cutoff=4)
    sim = mp.Simulation(cell_size=v(6.5,7.5,4),resolution=r,default_material=lo,geometry=geom,
        boundary_layers=[mp.PML(.75)],Courant=.5,symmetries=[mp.Mirror(mp.X),mp.Mirror(mp.Z)],
        sources=[mp.Source(drive,component=mp.Ey,center=v(0,1.25))])
    sim.init_sim()
    if sim.fields.dt!=.5/r or sim.fields.last_source_time()!=160:
        raise ValueError("Acquisition clock")
    return sim


def sample(sim):
    import meep as mp
    v = mp.Vector3
    values = f.row(sim)
    dimensions = np.array([5.,6.,2.5])
    sim.fields.synchronize_magnetic_fields()
    try:
        def detector(x,y,z,w,h):
            return sim.flux_in_box(mp.X,center=v(x,y,z),size=v(0,w,h))
        values.append(sim.field_energy_in_box(center=v(),size=v(*dimensions)))
        for j,direction in enumerate((mp.X,mp.Y,mp.Z)):
            for sign in (-1,1):
                axis = np.eye(3)[j]
                values.append(sign*sim.flux_in_box(direction,center=v(*(sign*axis*dimensions/2)),
                                                   size=v(*(dimensions*(1-axis)))))
        values.extend([sign*detector(sign*2.5,-1.875,0,2.25,2.5) for sign in (-1,1)])
        for x in X:
            values.extend((detector(x,-1.875,0,1.25,1.5),detector(x,-1.875,0,2.25,2.5),
                           detector(x,-2.75,0,.5,1.5),detector(x,-1.,0,.5,1.5),
                           detector(x,-1.875,-1.,2.25,.5),detector(x,-1.875,1.,2.25,.5)))
    finally:
        sim.fields.restore_magnetic_fields()
    if not np.isfinite(values).all():
        raise ArithmeticError("Flux")
    return values


def validate(values):
    if values.ndim!=2 or values.shape[1]!=46 or not np.isfinite(values).all():
        raise ValueError("Incomplete record")
    for i,j in ((11,12),(20,21),(12,28),(21,41)):
        np.testing.assert_array_equal(values[:,i],values[:,j])
    if not np.all(values[:,[4,13]]>0):
        raise ArithmeticError("Storage")
    s = values[:,22:].reshape(len(values),4,6)
    extra = s[:,:,0]+s[:,:,2:].sum(axis=2)
    scale = np.linalg.norm(s[:,:,1],axis=0)
    if not np.all(scale>0):
        raise ArithmeticError("Zero reference power")
    return np.linalg.norm(extra-s[:,:,1],axis=0)/scale


def check_pilot(full,resumed):
    np.testing.assert_array_equal(full,resumed)
    np.testing.assert_array_equal(full[:,0],np.arange(1,17)/8-80)
    errors = validate(full)
    if not np.all(errors<=1e-10):
        raise ArithmeticError("Pilot partition")
    return errors


def pilot(folder,bus,meta):
    folder.mkdir()
    sim = build(8,bus)
    for _ in range(1280):
        sim.fields.step()
    split = folder/"split"
    f.checkpoint(split,sim,meta,[])
    def collect(s):
        rows = []
        for i in range(32):
            s.fields.step()
            if i%2:
                rows.append(sample(s))
        return np.array(rows)
    full = collect(sim)
    sim.reset_meep()
    new = build(8,bus)
    f.restore(split,new,meta)
    resumed = collect(new)
    checksum = a.save(folder/"control.npz",full=full,resumed=resumed)
    print("partition",check_pilot(full,resumed),flush=True)
    f.write(folder/"run.json",dict(meta,pilot=checksum))


def verified(root):
    hashes = []
    for bus,case in enumerate(a.RING):
        path = root/f"r8-{case}"
        info = path/"run.json"
        if json.loads(info.read_bytes())!=dict(stamp(bool(bus),8),pilot=f.sha(path/"control.npz")):
            raise ValueError("Restart validation")
        with np.load(path/"control.npz") as d:
            check_pilot(d["full"],d["resumed"])
        hashes.append(f.sha(info))
    return hashes


def measure(root,r,case,resume):
    start = time.monotonic()
    f.preflight()
    bus = case=="loaded"
    meta = stamp(bus,r)
    folder = root/f"r{r}-{case}"
    if r==8:
        if resume:
            raise ValueError("Restart pilot")
        return pilot(folder,bus,meta)
    meta["pilots"] = verified(root)
    folder.mkdir(exist_ok=bool(resume))
    if (folder/"run.json").exists() or (resume and resume.resolve().parent!=folder.resolve()):
        raise ValueError("Complete or mismatched acquisition")
    sim = build(r,bus)
    rows = f.restore(resume,sim,meta) if resume else []
    first = sim.timestep()
    if rows and sample(sim)!=rows[-1]:
        raise ValueError("Restart prefix")
    while sim.meep_time()<320.25:
        sim.fields.step()
        t = sim.timestep()
        if t%(r//4)==0 and sim.meep_time()>=160:
            rows.append(sample(sim))
        if t%(80*r)==0:
            f.checkpoint(folder/f"{t}-{time.time_ns()}",sim,meta,rows)
    h = a.save(folder/"data.npz",rows=rows)
    values = np.array(rows)
    np.testing.assert_array_equal(values[:,0],np.arange(1283)/8)
    errors = validate(values)
    meta.update(data=h,cpu=sorted(os.sched_getaffinity(0)),start=first,steps=sim.timestep(),
                resume=f.sha(resume/"state.json") if resume else None,partition=errors.tolist(),
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,seconds=time.monotonic()-start)
    f.write(folder/"run.json",meta)
    print(meta,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("r",type=int,choices=(8,24,32))
    parser.add_argument("case",choices=a.RING)
    parser.add_argument("--resume",type=Path)
    measure(**vars(parser.parse_args()))
