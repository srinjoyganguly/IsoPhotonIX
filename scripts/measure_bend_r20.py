"""Independent 3D upper-port launches with the same physical probes as the r16 pair."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from scripts import measure_bend_xy as base
from scripts.measure_short_coupler import digest,native,solver

PLAN=base.PLAN.with_name("circuit-bend-r20-protocol.json")
ROOT=base.BASE/"r20-n2-cap300"


def inputs(i):
    base.control()
    for key,value in json.loads(PLAN.read_bytes())["sha256"].items():
        if digest(Path(key))!=value:
            raise ValueError(key)
    cfg=json.loads((ROOT/"config.json").read_bytes())
    old=json.loads((ROOT/"report.json").read_bytes())
    name=cfg["input_ports"][i]
    key=sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    ref=ROOT/(name+"-reference.npz")
    r=native.read_checkpoint(ref.with_suffix(".json"),ref,key+"/"+name)
    if not (all(old["valid_bins"]) and r["reference"]["settled"] and old["model"]==cfg["model"]):
        raise ValueError(name)
    return cfg,ref


def launch(root,i,role):
    import h5py
    mp=solver()
    from meep.simulation import FluxData
    cfg,ref=inputs(i)
    model=cfg["model"]
    folder=root/f"{i}-{role}"
    folder.mkdir()
    start=perf_counter()
    mp.verbosity(1)
    sim,mon=native.build_simulation(mp,model,i,20,False)
    material=base.change(mp,sim,folder,role=="cut")
    print(material,flush=True)
    with np.load(ref) as r:
        sim.load_minus_flux_data(mon[i],FluxData(E=r["E"],H=r["H"]))
        incident=r["incident"]
    device=native.run_until_settled(mp,sim,mon,model,cfg["max_after_source_time"],cfg["minimum_ringdown"])
    path=folder/"fields.npz"
    raw={}
    for j,p in mon.items():
        d=sim.get_flux_data(p)
        raw[f"E{j}"],raw[f"H{j}"]=d.E,d.H
    native.atomic_archive(path,**raw)
    print("Recorded",device["steps"],device["settled"],flush=True)
    values=[]
    for j,p in enumerate(model["ports"]):
        np.testing.assert_allclose(mp.get_flux_freqs(mon[j]),model["frequency_per_um"],rtol=0,atol=2e-15)
        amp,*_=native.project(mp,sim,mon[j],p,model,-p["inward_sign"],20)
        values.append(amp/incident)
    info=dict(material=material,device=device,s=native.as_pairs(np.array(values).T),raw=digest(path),
              plan=digest(PLAN),worker=digest(Path(__file__)),seconds=perf_counter()-start,
              peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,role=role,input=i,
              cpu=sorted(os.sched_getaffinity(0)),meep=mp.__version__,h5py=h5py.__version__)
    target=folder/"run.json"
    native.atomic_json(target,info)
    with target.with_suffix(".sha256").open("x") as f:
        f.write(digest(target))
    print(role,info["seconds"],info["peak_KiB"],flush=True)
    sim.reset_meep()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("index",type=int,choices=[1,3])
    p.add_argument("role",choices=["null","cut"])
    a=p.parse_args()
    launch(a.root,a.index,a.role)
