"""Paired CPU structure round trips with and without xy and yx dielectric coupling."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from scripts.measure_short_coupler import BASE, digest, native, solver

PLAN=Path("docs/verification/circuit-bend-xy-protocol.json")
ROOT=BASE/"r16-n2-cap300"
REF=ROOT/"left_upper-reference.npz"


def control():
    for file,h in json.loads(PLAN.read_bytes())["sha256"].items():
        if digest(Path(file))!=h:
            raise ValueError(file)
    cfg=json.loads((ROOT/"config.json").read_bytes())
    prior=json.loads((ROOT/"report.json").read_bytes())
    key=sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    r=native.read_checkpoint(REF.with_suffix(".json"),REF,key+"/left_upper")
    if (not r["reference"]["settled"] or not all(prior["valid_bins"])
            or prior["model"]!=cfg["model"] or cfg["input_ports"][1]!="left_upper"):
        raise ValueError("Unverified baseline")
    return cfg


def blocks(counts,total):
    i=0
    for h,c,d in zip(*np.nonzero(counts)):
        j=i+int(counts[h,c,d])
        if j<i or j>total or j-i!=counts[h,c,d]:
            raise ValueError("Bad structure layout")
        yield (c,d),slice(i,j)
        i=j
    if i!=total:
        raise ValueError("Incomplete structure")


def change(mp,sim,folder,cut):
    import h5py
    keys=((mp.Ex,mp.Y),(mp.Ey,mp.X))
    def probes():
        def cross(x,y):
            return [abs(sim.fields.get_chi1inv(c,d,mp.vec(x,y,0))) for c,d in keys]
        return [[max(t) for t in zip(*(cross(x/16,y/16) for x in domain for y in range(-26,27)))]
                for domain in (range(-126,-92),[-152,-76,76,152])]
    before=probes()
    if min(before[0])<1e-6 or max(before[1])>1e-8:
        raise ValueError(f"Unexpected off-diagonal support {before}")
    path=folder/"structure.h5"
    sim.dump_structure(str(path))
    with h5py.File(path,"r+") as f:
        counts=f["num_chi1inv"][:]
        a=f["chi1inv"][:]
        prior=sha256(a).hexdigest()
        count=[0,0]
        for key,index in blocks(counts,len(a)):
            if key in keys:
                count[keys.index(key)]+=int(np.count_nonzero(a[index]))
                if cut:
                    a[index]=0
                    f["chi1inv"][index]=0
        if min(count)==0 or not np.isfinite(a).all():
            raise ValueError("Missing tensor elements")
    sim.load_structure(str(path))
    after=probes()
    if after!=([[0.,0.],[0.,0.]] if cut else before):
        raise ValueError(f"Structure not applied {after}")
    check=folder/"check.h5"
    sim.dump_structure(str(check))
    with h5py.File(check) as f:
        if not np.array_equal(f["chi1inv"][:],a) or not np.array_equal(f["num_chi1inv"][:],counts):
            raise ValueError("Structure readback mismatch")
    return dict(before=before,after=after,nonzero=count,original=prior,active=sha256(a).hexdigest())


def run(root,role):
    import h5py
    mp=solver()
    from meep.simulation import FluxData
    cfg=control()
    folder=root/role
    folder.mkdir()
    start=perf_counter()
    model=cfg["model"]
    mp.verbosity(1)
    sim,mon=native.build_simulation(mp,model,1,16,False)
    material=change(mp,sim,folder,role=="cut")
    print(material,flush=True)
    with np.load(REF) as r:
        sim.load_minus_flux_data(mon[1],FluxData(E=r["E"],H=r["H"]))
        incident=r["incident"]
    device=native.run_until_settled(mp,sim,mon,model,cfg["max_after_source_time"],cfg["minimum_ringdown"])
    fields=folder/"fields.npz"
    raw={}
    for i,p in mon.items():
        data=sim.get_flux_data(p)
        raw[f"E{i}"],raw[f"H{i}"]=data.E,data.H
    native.atomic_archive(fields,**raw)
    print("Recorded",device["steps"],device["settled"],flush=True)
    values=[]
    for i,p in enumerate(model["ports"]):
        np.testing.assert_allclose(mp.get_flux_freqs(mon[i]),model["frequency_per_um"],rtol=0,atol=2e-15)
        amp,*_=native.project(mp,sim,mon[i],p,model,-p["inward_sign"],16)
        values.append(amp/incident)
    info=dict(material=material,device=device,s=native.as_pairs(np.array(values).T),raw=digest(fields),
              plan=digest(PLAN),worker=digest(Path(__file__)),seconds=perf_counter()-start,
              peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,role=role,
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
    p.add_argument("role",choices=["null","cut"])
    a=p.parse_args()
    run(a.root,a.role)
