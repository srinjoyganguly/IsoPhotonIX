"""Independent native 1D refinement. No app resolution or material overrides."""
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scripts import predict_film_mat01 as p

f = p.f
CONTROL = p.PLAN.with_name("refine-film-mat01-reversal.json")
PIN = "8a8751bd9881006a93fab46730fe77c29e175b8d93a2cdc1bfbccf5aad649dea"


def inputs(root,temp):
    p.plan()
    if f.sha(CONTROL)!=PIN:
        raise ValueError("Changed reversal test")
    extra = json.loads(CONTROL.read_bytes())
    file = root/"index.json"
    if f.sha(file)!=extra["index"] or extra["plan"]!=p.PIN:
        raise ValueError("Different forecasts")
    data = json.loads(file.read_bytes())
    if data["forecast"]!=f.sha(p.__file__) or data["plan"]!=p.PIN:
        raise ValueError("Changed forecast script")
    row = data["temperatures"][str(temp)]
    if temp==45:
        row["summary"]["selected"] = sorted(row["summary"]["selected"]+extra["additional"])
    path = root/f"{temp}.npz"
    if f.sha(path)!=row["sha"]:
        raise ValueError("Changed predictions")
    with np.load(path) as raw:
        return row,{k:raw[k] for k in raw.files}


def stage(material,r,incoming):
    import meep as mp
    v = mp.Vector3
    lower,upper = 1/.83784,1/.74251
    mid,width = (upper+lower)/2,upper-lower
    source = mp.Source(mp.GaussianSource(mid,fwidth=2*width,cutoff=6),mp.Ex,center=v(z=-2.25))
    @lru_cache(maxsize=16)
    def layer(fill):
        if not fill:
            return mp.air
        osc = [mp.LorentzianSusceptibility(frequency=u["resonance_per_um"],
               gamma=u["gamma_per_um"],sigma=fill*u["delta_epsilon"]) for u in material["poles"]]
        return mp.Medium(epsilon=1+fill*(material["epsilon_inf"]-1),E_susceptibilities=osc)
    def index(x):
        return layer(max(0.,min(1.,.112*r+.5-abs(r*x.z))))
    options = {} if incoming is None else dict(extra_materials=[layer(1.)],default_material=index,
                                                eps_averaging=False)
    sim = mp.Simulation(dimensions=1,cell_size=v(z=8),boundary_layers=[mp.PML(1)],resolution=r,
                        sources=[source],Courant=.5,**options)
    try:
        planes = [v(z=z) for z in (-1.5,1.5)]
        probes = [sim.add_dft_fields([mp.Ex],mid,width,9,center=x,size=v(),decimation_factor=1)
                  for x in planes]
        powers = [sim.add_flux(mid,width,9,mp.FluxRegion(center=x,direction=mp.Z),decimation_factor=1)
                  for x in planes]
        if incoming is not None:
            sim.load_minus_flux_data(powers[0],incoming)
        def sample():
            return np.array([[np.asarray(sim.get_dft_array(g,mp.Ex,i)).item()
                              for i in range(8,-1,-1)] for g in probes])
        sim.run(until_after_sources=240*.299792458)
        early = sample()
        sim.run(until=240*.299792458)
        if sim.fields.dt!=.5/r:
            raise ValueError("Clock")
        record = dict(early=early,late=sample(),steps=sim.timestep(),
                      power=np.array([mp.get_fluxes(g) for g in powers])[:,::-1])
        return record,sim.get_flux_data(powers[0]) if incoming is None else None
    finally:
        sim.reset_meep()


def measure(root,temp,r):
    start = time.monotonic()
    stamp = f.preflight()
    settings,_ = inputs(root,temp)
    if r not in settings["summary"]["selected"]:
        raise ValueError("Unregistered mesh")
    path = root/f"t{temp}-r{r}"
    path.mkdir()
    reference,flux = stage(settings["material"],r,None)
    film,_ = stage(settings["material"],r,flux)
    file = path/"signals.npz"
    with file.open("xb") as out:
        np.savez(out,**{k:np.array([reference[k],film[k]]) for k in film})
    stamp.update(code=f.sha(__file__),reversal=PIN,mesh=r,temp=temp,sha=f.sha(file),
                 cpu=sorted(os.sched_getaffinity(0)),seconds=time.monotonic()-start,
                 peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    f.write(path/"run.json",stamp)
    print(temp,r,film["steps"],stamp["sha"],stamp["seconds"],stamp["peak_kib"],flush=True)


def ratios(wave,late):
    front,back = late[1]/late[0]
    k = 2j*np.pi/wave
    return np.array([(front-1)*np.exp(-2*k*(1.5-.112)),back*np.exp(k*.224)])


def signals(root,temp,r,wave):
    path = root/f"t{temp}-r{r}"
    stamp = json.loads((path/"run.json").read_bytes())
    source = path/"signals.npz"
    key = dict(code=f.sha(__file__),reversal=PIN,mesh=r,temp=temp,sha=f.sha(source),
               library=f.LIBRARY,version="1.35.0")
    if any(stamp[k]!=v for k,v in key.items()) or len(stamp["cpu"])!=1:
        raise ValueError("Acquisition changed")
    with np.load(source) as raw:
        early,late,power = (raw[k] for k in ("early","late","power"))
        if raw["steps"][0]!=raw["steps"][1] or any(a.shape!=(2,2,9) or not np.isfinite(a).all()
                                                   for a in (early,late,power)):
            raise ValueError("Invalid signals")
    ref = abs(late[0])
    drift = np.max(abs(late-early)/ref,axis=(0,1))
    valid = ((ref>1e-3*ref.max(axis=1)[:,None]).all(axis=0)&(drift<=1e-5)&(power[0]>0).all(axis=0))
    measured = ratios(wave,late)
    balance = power[1]/power[0]*np.array([[-1],[1]])
    report = dict(sha=key["sha"],valid=int(valid.sum()),drift=drift.max(),
                  flux=abs(balance-abs(measured)**2).max())
    return report,measured


def review(root,product):
    ref = product/"r320"/"arrays.npz"
    if f.sha(ref)!=p.plan()["reference"]:
        raise ValueError("Original data changed")
    results = {}
    for temp in p.TEMPERATURES:
        settings,test = inputs(root,temp)
        target = p.observable(test["exact"])
        rows,delta = {},{}
        for r in settings["summary"]["selected"]:
            rec,observed = signals(root,temp,r,test["wave"])
            predicted = test["prediction"][int(r-test["steps"][0])]
            expected = abs(p.observable(predicted)-target)
            err = abs(p.observable(observed)-target)
            delta[r] = err
            rec.update(yee=abs(observed-predicted).max(axis=1),maximum=err.max(axis=1),
                       within=(err<.002).sum(axis=1),disagreements=int(np.sum((expected<.002)!=(err<.002))))
            if (temp,r)==(45,320):
                with np.load(ref) as baseline:
                    rec["replay"] = abs(observed-np.array([baseline["r"],baseline["t"]])).max()
            rows[r] = rec
        checks = [(delta[b]<delta[a]).sum(axis=1) for a,b in zip(p.MESHES,p.MESHES[1:])]
        results[temp] = dict(summary=settings["summary"],native=rows,improved=checks)
    return dict(plan=p.PIN,reversal=PIN,code=f.sha(__file__),results=results)


if __name__=="__main__":
    root = Path(sys.argv[1])
    if sys.argv[2]=="review":
        data = review(root,Path(sys.argv[3]))
        text = json.dumps(data,separators=(",",":"),allow_nan=False,default=lambda x:x.tolist())
        with Path(sys.argv[4]).open("xb") as out:
            out.write(gzip.compress(text.encode(),mtime=0))
    else:
        measure(root,int(sys.argv[2]),int(sys.argv[3]))
