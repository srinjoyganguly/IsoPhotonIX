"""Checkpointed upper-right CPU drive. Use fresh per-stage folders."""
from hashlib import file_digest
import json
import os
from pathlib import Path
import resource
import sys
from time import monotonic

import numpy as np
from scripts import measure_bend_opposite as parent
from scripts.measure_short_coupler import native,solver

PLAN=Path("docs/verification/circuit-bend30-protocol.json")
ROOT=Path("datasets/bend30")


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def model():
    for name,h in read(PLAN)["sha256"].items():
        if sha(Path(name))!=h:
            raise ValueError(name)
    a,b=(parent.inputs(m,False)[0] for m in (16,20))
    if a!=b:
        raise ValueError("Changed circuit")
    return a


def data(s,mon):
    return {c+str(i):getattr(s.get_flux_data(m),c) for i,m in mon.items() for c in "EH"}


def restore(s,mon,raw):
    from meep.simulation import FluxData
    for i,m in mon.items():
        s.load_flux_data(m,FluxData(*(raw[c+str(i)] for c in "EH")))
    for k,v in data(s,mon).items():
        np.testing.assert_array_equal(v,raw[k])


def clock(mp,s,mon,folder,identity):
    # PyMeep 1.35 dump_fields alone did not restore the exact monitor state.
    start=monotonic()
    record=folder/"checkpoint.json"
    z=dict(identity=identity,history=[],peak=0.,norm=0.,series=[],resumes=[])
    prev=None
    def vector(raw):
        return np.concatenate([raw[c+str(j)] for j in mon for c in "EH"])
    if record.exists():
        z=read(record)
        slot=folder/z["slot"]
        if (identity!=z["identity"] or [sha(slot.with_suffix(ext)) for ext in (".h5",".npz")]!=z["sha"]):
            raise ValueError("Changed simulation checkpoint")
        s.load_fields(str(slot.with_suffix(".h5")))
        with np.load(slot.with_suffix(".npz")) as a:
            restore(s,mon,a)
            prev=vector(a)
        if s.timestep()!=z["steps"]:
            raise ValueError("Changed clock")
        z["resumes"].append(z["steps"])
    h=z["history"]
    end=s.fields.last_source_time()
    box=mp.Volume(center=mp.Vector3(),size=s.cell_size)
    def good():
        return len(h)>=2 and all(t>end and e<=1e-4 and a<=.002 for t,e,a in h[-2:])
    def sample(sim):
        nonlocal prev,start
        t=float(sim.meep_time())
        if h and t==h[-1][0]:
            return
        energy=abs(float(sim.field_energy_in_box(box=box)))
        raw=data(sim,mon)
        current=vector(raw)
        if not np.isfinite(energy) or not np.isfinite(current).all():
            raise ValueError("Invalid field")
        z["peak"]=max(z["peak"],energy)
        z["norm"]=max(z["norm"],float(np.linalg.norm(current)))
        change=float(np.linalg.norm(current-prev)/z["norm"]) if prev is not None and z["norm"] else 1.
        prev=current
        h.append([t,energy/z["peak"] if z["peak"] else 1.,change])
        print(h[-1],round(monotonic()-start,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        if len(h)%4==0 and not good():
            slot=folder/("odd" if len(h)%8 else "even")
            sim.dump_fields(str(slot.with_suffix(".h5")))
            native.atomic_archive(slot.with_suffix(".npz"),**raw)
            z.update(slot=slot.name,steps=sim.timestep(),sha=[sha(slot.with_suffix(ext)) for ext in (".h5",".npz")])
            z["series"].append([z["steps"],*z["sha"],monotonic()-start])
            native.atomic_json(record,z)
            start=monotonic()
    s.run(mp.at_every(8.,sample),until=lambda sim:sim.meep_time()>=end+300 or (good() and sim.meep_time()>=end+32))
    return dict(settled=good() and s.meep_time()>=end+32,elapsed_fs=s.meep_time()/native.C_UM_PER_FS,
                source_end_fs=end/native.C_UM_PER_FS,steps=s.timestep(),history=h,consecutive_required=2,
                energy_limit=1e-4,complex_monitor_increment_limit=.002,series=z["series"],
                resumes=z["resumes"],tail=monotonic()-start)


def key(mp,m):
    if m not in (24,28):
        raise ValueError(m)
    return dict(plan=sha(PLAN),clock=sha(Path(__file__)),mesh=m,library=sha(Path(mp._meep.__file__)),
                version=mp.__version__,target="cpu")


def save(s,mon,folder,identity):
    mp=solver()
    path=folder/"fields.npz"
    report=folder/"stage.json"
    if not report.exists():
        stage=clock(mp,s,mon,folder,identity)
        native.atomic_archive(path,**data(s,mon))
        native.atomic_json(report,dict(key=identity,stage=stage,raw=sha(path),cpu=sorted(os.sched_getaffinity(0)),
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    r=read(report)
    if r["key"]!=identity or sha(path)!=r["raw"] or not parent.settled(r["stage"],identity["mesh"]):
        raise ValueError(report)
    with np.load(path) as a:
        restore(s,mon,a)


if __name__=="__main__":
    m=int(sys.argv[1])
    mp=solver()
    mp.verbosity(0)
    identity=key(mp,m)
    folder=ROOT/f"ref{m}"
    folder.mkdir(exist_ok=True)
    obj=model()
    s,mon=native.build_simulation(mp,obj,3,m,True)
    mon[1]=s.add_flux(1/1.55,.04,3,mp.FluxRegion(center=mp.Vector3(-9.5,1.25),
                      size=mp.Vector3(0,*obj["aperture"]),direction=mp.X),decimation_factor=1)
    save(s,mon,folder,identity)
    s.reset_meep()
