"""Independent guide excitation in the opposite lateral reflection symmetry."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import time

import numpy as np

from scripts import lead_mat01 as l

a,f = l.a,l.f
PLAN = l.PLAN.with_name("odd-mat01-plan.json")
PIN = "57029e1e9d736cbebecbb4115bb67d6b2106933d441d739d2bdbd0b8529de962"


def stamp(r, case):
    parent = l.registration()
    if f.sha(PLAN)!=PIN:
        raise ValueError("Different launch plan")
    record = json.loads(PLAN.read_bytes())
    if (parent["solver"]!=record["solver"] or parent["plan"]!=record["registration"]
            or f.sha(a.__file__)!=record["guide"] or a.PIN!=f.sha(a.PLAN)
            or f.sha(f.__file__)!=json.loads(a.PLAN.read_bytes())["worker"]):
        raise ValueError("Different guide")
    return dict(launch=f.sha(__file__),registration=PIN,resolution=r,case=case,
                library=f.LIBRARY,numpy=np.__version__)


def build(r,case):
    import meep as mp
    v = mp.Vector3
    parity = mp.EVEN_Y+mp.EVEN_Z
    freq = int(case[1:])/100
    src = mp.EigenModeSource(src=mp.GaussianSource(freq,fwidth=.1,cutoff=4),**a.plane(-1.25),
                             direction=mp.X,eig_band=1,eig_match_freq=True,eig_parity=parity,
                             eig_resolution=2*r,eig_tolerance=1e-12)
    guide = mp.Block(center=v(0,a.Y),size=v(mp.inf,.5,.25),material=mp.Medium(index=3.48))
    sim = mp.Simulation(cell_size=v(5.5,6.5,3),resolution=r,default_material=mp.Medium(index=1.44),
                        geometry=[guide],boundary_layers=[mp.PML(.75)],Courant=.5,
                        symmetries=[mp.Mirror(mp.Z)],sources=[src])
    sim.init_sim()
    if sim.fields.dt!=.5/r or sim.fields.last_source_time()!=80:
        raise ValueError("Wrong clock")
    mode = sim.get_eigenmode(freq,mp.X,mp.Volume(**a.plane(-1.25)),1,v(),parity=parity,
                             resolution=2*r,eigensolver_tol=1e-12)
    info = [mode.freq,mode.k.x/freq,mode.group_velocity]
    if abs(info[0]-freq)>1e-7 or not np.isfinite(info).all():
        raise ArithmeticError("Unresolved source mode")
    return sim,info


def pilot(folder,entry):
    folder.mkdir()
    sim,info = build(8,"g64")
    for _ in range(640):
        sim.fields.step()
    def record(s):
        out = []
        for i in range(32):
            s.fields.step()
            if i%2:
                row,v = a.sample(s,False)
                out.append(np.r_[row,v.ravel()])
        return np.array(out)
    split = folder/"split"
    f.checkpoint(split,sim,entry,[])
    direct = record(sim)
    sim.reset_meep()
    clone,again = build(8,"g64")
    np.testing.assert_allclose(info,again,atol=1e-7,rtol=0)
    f.restore(split,clone,entry)
    restored = record(clone)
    h = a.save(folder/"pilot.npz",direct=direct,resumed=restored)
    np.testing.assert_array_equal(direct,restored)
    if not np.isfinite(direct).all() or not np.any(direct[:,1:]):
        raise ValueError("Invalid pilot")
    f.write(folder/"pilot.json",dict(entry,sha=h))


def verified(root):
    p = root/"r8-g64"
    key = dict(stamp(8,"g64"),sha=f.sha(p/"pilot.npz"))
    if json.loads((p/"pilot.json").read_bytes())!=key:
        raise ValueError("Different pilot")
    with np.load(p/"pilot.npz") as data:
        np.testing.assert_array_equal(data["direct"],data["resumed"])
    return f.sha(p/"pilot.json")


def acquire(root,r,case,resume):
    start = time.monotonic()
    f.preflight()
    key = stamp(r,case)
    folder = root/f"r{r}-{case}"
    if r==8:
        if case!="g64" or resume:
            raise ValueError("Pilot only")
        return pilot(folder,key)
    key.update(pilot=verified(root))
    folder.mkdir(exist_ok=bool(resume))
    if (folder/"run.json").exists():
        raise FileExistsError("Complete acquisition")
    sim,info = build(r,case)
    y,z,w = a.grid(sim)
    rows,fields,parts = [],[],{}
    if resume:
        if resume.resolve().parent!=folder.resolve():
            raise ValueError("Mismatched path")
        header = json.loads((resume/"state.json").read_bytes())
        parts = header["parts"]
        if any(not re.fullmatch(r"\d+-\d+\.npy",k) or f.sha(folder/k)!=h for k,h in parts.items()):
            raise ValueError("Invalid prefix")
        rows = f.restore(resume,sim,dict(key,parts=parts))
        if len(rows)!=sum(len(np.load(folder/k,mmap_mode="r")) for k in parts):
            raise ArithmeticError("Incomplete prefix")
    first = sim.timestep()
    for i in range(first+int(bool(resume)),240*r+1):
        if i:
            sim.fields.step()
        if i%(r//4)==0:
            row,value = a.sample(sim,False)
            if not np.isfinite(row).all() or not np.isfinite(value).all():
                raise ArithmeticError("Nonfinite sample")
            rows.append(row)
            fields.append(value)
        if i and i%(80*r)==0:
            label = f"{i}-{time.time_ns()}"
            p = folder/(label+".npy")
            with p.open("xb") as out:
                np.save(out,np.array(fields))
            fields.clear()
            parts[p.name] = f.sha(p)
            if i<240*r:
                f.checkpoint(folder/label,sim,dict(key,parts=parts),rows)
    np.testing.assert_array_equal(np.array(rows)[:,0],np.arange(961)/8)
    if sim.timestep()!=240*r:
        raise ArithmeticError("Wrong terminal step")
    key.update(cpu=sorted(os.sched_getaffinity(0)),steps=sim.timestep(),source=info,
               start=first,resume=f.sha(resume/"state.json") if resume else None,parts=parts,
               data=a.save(folder/"data.npz",rows=rows,y=y,z=z,w=w),
               peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               seconds=time.monotonic()-start)
    f.write(folder/"run.json",key)
    print(key,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("r",type=int,choices=(8,24,32))
    p.add_argument("case",choices=a.GUIDE)
    p.add_argument("--resume",type=Path)
    acquire(**vars(p.parse_args()))
