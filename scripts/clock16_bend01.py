"""Shorter checkpoint spacing with the original two settling criteria."""
from contextlib import nullcontext
import os
from pathlib import Path
import resource
import sys
from time import monotonic

import numpy as np
from scripts import clock_bend01 as guard, splice_bend01 as splice

b,c = guard.b,guard.c
PLAN = b.PLAN.with_name("circuit01-clock16.txt")
PIN = "7d4db9ff02a9108239c9d1501ce2b0550c931e8667f18e5ea93f708b015c0141"


def identity():
    if c.sha(PLAN)!=PIN:
        raise ValueError("Checkpoint plan")
    return dict(protocol=PIN,driver=c.sha(Path(__file__)),interval=16)


def clock(mp,s,mon,folder,key):
    """Every second sample, even if only one of the two tests has passed."""
    t0 = monotonic()
    p = folder/"checkpoint.json"
    z = dict(identity=key,timer=identity(),history=[],peak=0.,norm=0.,series=[],resumes=[])
    previous = None

    def vector(raw):
        return np.concatenate([raw[h+str(i)] for i in mon for h in "EH"])

    if p.exists():
        a = c.read(p)
        if a["identity"]!=key or a["timer"]!=identity() or a["slot"] not in ("even","odd"):
            raise ValueError("Changed restart")
        slot = folder/a["slot"]
        if a["sha"]!=[c.sha(slot.with_suffix(ext)) for ext in (".h5",".npz")]:
            raise ValueError("Incomplete restart")
        s.load_fields(str(slot.with_suffix(".h5")))
        with np.load(slot.with_suffix(".npz")) as raw:
            c.restore(s,mon,raw)
            previous = vector(raw)
        if s.timestep()!=a["steps"] or s.meep_time()!=a["history"][-1][0]:
            raise ValueError("Restart time")
        z = a
        z["resumes"].append(s.timestep())
    initial = s.timestep()
    h = z["history"]
    end = s.fields.last_source_time()
    volume = mp.Volume(center=mp.Vector3(),size=s.cell_size)

    def settled():
        return len(h)>=2 and all(t>end and e<=1e-4 and d<=.002 for t,e,d in h[-2:])

    def record(sim):
        nonlocal previous,t0
        t = float(sim.meep_time())
        if h and t==h[-1][0]:
            return
        energy = abs(float(sim.field_energy_in_box(box=volume)))
        raw = c.data(sim,mon)
        current = vector(raw)
        if not np.isfinite(energy) or not np.isfinite(current).all() or t!=8*(len(h)+1):
            raise ValueError("Invalid observation")
        z["peak"] = max(z["peak"],energy)
        z["norm"] = max(z["norm"],float(np.linalg.norm(current)))
        d = float(np.linalg.norm(current-previous)/z["norm"]) if previous is not None and z["norm"] else 1.
        previous = current
        h.append([t,energy/z["peak"] if z["peak"] else 1.,d])
        print(h[-1],round(monotonic()-t0,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        if len(h)%2==0:
            slot = folder/("odd" if len(h)%4 else "even")
            sim.dump_fields(str(slot.with_suffix(".h5")))
            c.native.atomic_archive(slot.with_suffix(".npz"),**raw)
            z.update(slot=slot.name,steps=sim.timestep(),sha=[c.sha(slot.with_suffix(e)) for e in (".h5",".npz")])
            z["series"].append([z["steps"],*z["sha"],monotonic()-t0])
            c.native.atomic_json(p,z)
            t0 = monotonic()

    # A checkpoint is taken inside the callback, before that step advances.
    s.run(mp.at_every(8.,record),until=lambda sim:sim.meep_time()>=end+300 or
          (sim.timestep()>initial and settled() and sim.meep_time()>=end+32))
    return dict(settled=settled() and s.meep_time()>=end+32,steps=s.timestep(),history=h,
                elapsed_fs=s.meep_time()/c.native.C_UM_PER_FS,source_end_fs=end/c.native.C_UM_PER_FS,
                energy_limit=1e-4,complex_monitor_increment_limit=.002,consecutive_required=2,
                timer=z["timer"],series=z["series"],resumes=z["resumes"],tail=monotonic()-t0)


def acquire(m,L):
    if m not in (24,28) or L not in (1,3):
        raise ValueError("Only the two finer meshes")
    mp = c.solver()
    mp.verbosity(0)
    with (splice.splice(m,L) if L==3 else nullcontext()):
        s,mon,src,key,ref,_ = b.build(mp,m,L)
    out,key = guard.identify(src,key)
    if key["earlier"]:
        raise ValueError("New runs only")
    out.mkdir(exist_ok=True,parents=True)
    s.load_minus_flux_data(mon[3],b.incident(ref,m))
    report,raw = out/"stage.json",out/"fields.npz"
    print("Ready",key,identity(),flush=True)
    if not report.exists():
        stage = clock(mp,guard.Guard(mp,s,mon,src,out,key),mon,out,key)
        c.native.atomic_archive(raw,**c.data(s,mon))
        c.native.atomic_json(report,dict(key=key,stage=stage,raw=c.sha(raw),cpu=sorted(os.sched_getaffinity(0)),
                                      peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    if c.read(report)["stage"]["timer"]!=identity():
        raise ValueError("Different timer")
    print(b.r.stage(out,key),guard.check(out,key),flush=True)
    with np.load(raw) as data:
        c.restore(s,mon,data)
    s.reset_meep()


if __name__=="__main__":
    acquire(*map(int,sys.argv[1:]))
