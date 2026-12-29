"""Full right-upper launch with the left experiment's exact material, no saved fields."""
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import shutil
import sys
from time import perf_counter

import numpy as np
from scripts import transfer_bend as w
from scripts.review_transfer_bend import digest, settled, values

PLAN=w.PLAN.with_name("circuit-bend-opposite-protocol.json")
native=w.native


def inputs(m,cut):
    if m not in (16,20) or cut and m!=16:
        raise ValueError(m)
    for f,h in json.loads(PLAN.read_bytes())["sha256"].items():
        if digest(Path(f))!=h:
            raise ValueError(f)
    cfg=w.inputs(m)[0]
    base=w.fine.base.BASE/f"r{m}-n2-cap300"
    key=sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()).hexdigest()+"/right_upper"
    ref=base/"right_upper-reference.npz"
    inc=native.read_checkpoint(ref.with_suffix(".json"),ref,key)
    null=native.read_checkpoint(base/"right_upper.json",base/"right_upper-monitors.npz",key)
    if (not settled(inc["reference"],m) or null["reference"]!=inc["reference"]
            or not settled(null["device"],m) or cfg["input_ports"][3]!="right_upper"):
        raise ValueError("Reference")
    if cut:
        folder=Path("datasets/circuit-junction-length/cut")
        old=json.load(gzip.open(PLAN.with_name("circuit-bend-xy.json.gz")))["cut"]
        source=folder/"structure.h5.gz"
    else:
        folder=Path("datasets/circuit-bend-transfer")/str(m)
        old=json.load(gzip.open(w.PLAN.with_suffix(".json.gz")))[str(m)]
        source=folder/"transfer.h5.gz"
    path=folder/"run.json"
    a=json.loads(path.read_bytes())
    if (digest(path)!=old["receipt"] or digest(folder/"fields.npz")!=a["raw"]
            or a["s"]!=old["s"] or not settled(a["device"],m)):
        raise ValueError(path)
    return cfg["model"],ref,null,source,a["material"] if cut else a


def main(root,m,cut):
    start=perf_counter()
    mp=w.solver()
    import h5py
    from meep.simulation import FluxData
    model,ref,null,source,material=inputs(m,cut)
    folder=root/("cut" if cut else str(m))
    folder.mkdir()
    path=folder/"structure.h5"
    with gzip.open(source) as z,path.open("xb") as f:
        shutil.copyfileobj(z,f)
    if not cut and digest(path)!=material["file"]:
        raise ValueError(path)
    with h5py.File(path) as f:
        if w.fd.digest(f["chi1inv"][:])!=material["active"]:
            raise ValueError("Tensor")
    class Restored:
        def __getattr__(self,name):
            return getattr(mp,name)

        def Simulation(self,**kw):
            kw["geometry"]=[]
            s=mp.Simulation(**kw)
            s.load(str(folder),load_fields=False)
            return s

    mp.verbosity(0)
    sim,mon=native.build_simulation(Restored(),model,3,m,False)
    with np.load(ref) as r:
        incident=r["incident"]
        data=FluxData(E=r["E"],H=r["H"])
    sim.load_flux_data(mon[3],data)
    replay=native.project(mp,sim,mon[3],model["ports"][3],model,-1,m)[0]
    error=float(max(abs(replay-incident)))
    np.testing.assert_allclose(replay,incident,rtol=0,atol=1e-8,equal_nan=False)
    sim.reset_meep()
    sim,mon=native.build_simulation(Restored(),model,3,m,False)
    tmp=folder/"readback.h5"
    sim.dump_structure(str(tmp))
    with h5py.File(path) as f,h5py.File(tmp) as g:
        if set(f)!=set(g) or any(f[k].dtype!=g[k].dtype or not np.array_equal(f[k][()],g[k][()]) for k in f):
            raise ValueError("Readback")
    w.probe(mp,sim,material.get("checks",[]))
    info=dict(plan=digest(PLAN),worker=digest(Path(__file__)),mesh=m,cut=cut,source=digest(source),
              original=material["original"],active=material["active"],file=digest(path),readback=digest(tmp),
              incident_error=error,cpu=sorted(os.sched_getaffinity(0)),meep=mp.__version__)
    native.atomic_json(folder/"verified.json",info)
    print("Verified",info,flush=True)
    sim.load_minus_flux_data(mon[3],data)
    mp.verbosity(1)
    stage=native.run_until_settled(mp,sim,mon,model,300,32)
    raw=folder/"fields.npz"
    native.atomic_archive(raw,**{f"{c}{j}":getattr(sim.get_flux_data(p),c) for j,p in mon.items() for c in "EH"})
    native.atomic_json(folder/"stage.json",stage)
    mp.verbosity(0)
    s=[]
    for i,p in enumerate(model["ports"]):
        np.testing.assert_allclose(mp.get_flux_freqs(mon[i]),model["frequency_per_um"],rtol=0,atol=2e-15)
        s.append(native.project(mp,sim,mon[i],p,model,-p["inward_sign"],m)[0]/incident)
    native.atomic_json(folder/"run.json",dict(info,raw=digest(raw),device=stage,s=native.as_pairs(np.array(s).T),
        seconds=perf_counter()-start,KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(stage["steps"],stage["settled"])


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:]==["cut"])
