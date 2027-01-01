"""Measure missing aperture power in a separate centred straight guide."""
import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
from scripts import parity_mat01 as p

a,f,l = p.a,p.f,p.l
PLAN = a.PLAN.with_name("tails-mat01-plan.json")
PIN = "1444868693023592bd2dd370bf8d5f1f8dc38a899ec384361006670c87e46611"
CARRIERS = (64,61,67)


def key(r,b,k):
    if f.sha(PLAN)!=PIN:
        raise ValueError("Different registration")
    spec = json.loads(PLAN.read_bytes())
    if f.sha(p.__file__)!=spec["review"] or spec["parent"]!=p.odd.PIN:
        raise ValueError("Different analysis")
    p.odd.stamp(8,"g64")
    return dict(plan=PIN,worker=f.sha(__file__),r=r,branch=b,k=k,library=f.LIBRARY,numpy=np.__version__)


def build(r,b,k):
    import meep as mp
    v = mp.Vector3
    parity = mp.EVEN_Z+(mp.EVEN_Y if b else mp.ODD_Y)
    w,box = k/100,dict(center=v(-1.25),size=v(0,4,4))
    src = mp.EigenModeSource(src=mp.GaussianSource(w,fwidth=.1,cutoff=4),**box,direction=mp.X,
                            eig_band=1,eig_match_freq=True,eig_parity=parity,
                            eig_resolution=2*r,eig_tolerance=1e-12)
    core = mp.Block(size=v(mp.inf,.5,.25),material=mp.Medium(index=3.48))
    sim = mp.Simulation(cell_size=v(5.5,6.5,5.5),default_material=mp.Medium(index=1.44),
                        geometry=[core],sources=[src],resolution=r,Courant=.5,boundary_layers=[mp.PML(.75)],
                        symmetries=[mp.Mirror(mp.Z),mp.Mirror(mp.Y,phase=1 if b else -1)])
    sim.init_sim()
    if sim.fields.dt!=.5/r or sim.fields.last_source_time()!=80:
        raise ValueError("Clock")
    mode = sim.get_eigenmode(w,mp.X,mp.Volume(**box),1,v(),parity=parity,
                             resolution=2*r,eigensolver_tol=1e-12)
    info = [mode.freq,mode.k.x/w,mode.group_velocity]
    if not np.isfinite(info).all() or abs(info[0]-w)>1e-7:
        raise ValueError("Mode")
    return sim,info


def sample(sim):
    import meep as mp
    v = mp.Vector3
    sim.fields.synchronize_magnetic_fields()
    try:
        powers = [sim.flux_in_box(mp.X,center=v(x),size=v(0,y,z))
                  for x in a.X for y,z in ((1.25,1.5),(3,3),(4,4))]
    finally:
        sim.fields.restore_magnetic_fields()
    if not np.isfinite(powers).all():
        raise ArithmeticError("Native flux")
    return [sim.meep_time()]+powers


def pilot(path,b,entry):
    path.mkdir()
    sim,info = build(8,b,64)
    for _ in range(640):
        sim.fields.step()
    def collect(s):
        values = []
        for i in range(32):
            s.fields.step()
            if i%2:
                values.append(sample(s))
        return np.array(values)
    split = path/"split"
    f.checkpoint(split,sim,entry,[])
    first = collect(sim)
    sim.reset_meep()
    second,again = build(8,b,64)
    np.testing.assert_allclose(info,again,atol=1e-7,rtol=0)
    f.restore(split,second,entry)
    after = collect(second)
    h = a.save(path/"split.npz",direct=first,continued=after)
    np.testing.assert_array_equal(first,after)
    if not np.any(first[:,1:]):
        raise ArithmeticError("Empty pilot")
    f.write(path/"pilot.json",dict(entry,sha=h))


def verified(root):
    entries = []
    for b in (0,1):
        path = root/f"r8-b{b}-64"
        entry = dict(key(8,b,64),sha=f.sha(path/"split.npz"))
        if json.loads((path/"pilot.json").read_bytes())!=entry:
            raise ValueError("Different pilot")
        with np.load(path/"split.npz") as d:
            np.testing.assert_array_equal(d["direct"],d["continued"])
        entries.append(f.sha(path/"pilot.json"))
    return entries


def acquire(root,r,b,k,resume):
    begin = time.monotonic()
    f.preflight()
    entry = key(r,b,k)
    folder = root/f"r{r}-b{b}-{k}"
    if r==8:
        if k!=64 or resume:
            raise ValueError("Pilot only")
        return pilot(folder,b,entry)
    entry["pilots"] = verified(root)
    folder.mkdir(exist_ok=bool(resume))
    if (folder/"run.json").exists():
        raise FileExistsError("Complete control")
    sim,info = build(r,b,k)
    rows = []
    if resume:
        if resume.resolve().parent!=folder.resolve():
            raise ValueError("Different case")
        rows = f.restore(resume,sim,entry)
    first = sim.timestep()
    for i in range(first+int(bool(resume)),240*r+1):
        if i:
            sim.fields.step()
        if i%(r//4)==0:
            rows.append(sample(sim))
        if i in (80*r,160*r):
            f.checkpoint(folder/f"{i}-{time.time_ns()}",sim,entry,rows)
    np.testing.assert_array_equal(np.array(rows)[:,0],np.arange(961)/8)
    if sim.timestep()!=240*r:
        raise ArithmeticError("Clock")
    entry.update(steps=sim.timestep(),cpu=sorted(os.sched_getaffinity(0)),source=info,start=first,
                 resume=f.sha(resume/"state.json") if resume else None,
                 data=a.save(folder/"data.npz",rows=rows),
                 peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,seconds=time.monotonic()-begin)
    f.write(folder/"run.json",entry)
    print(entry,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("r",type=int,choices=(8,24,32))
    parser.add_argument("b",type=int,choices=(0,1))
    parser.add_argument("k",type=int,choices=CARRIERS)
    parser.add_argument("--resume",type=Path)
    acquire(**vars(parser.parse_args()))
