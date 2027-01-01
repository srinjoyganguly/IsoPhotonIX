"""Measure propagation inside both interaction sections of the long test mask."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np
from scripts import beat_bend01 as modes, clock16_bend01 as timer
from scripts.bend30_bands import encoded

b,c = modes.b,modes.c
PLAN = b.PLAN.with_name("circuit01-line.txt")
PIN = "42be6916aa77856def95bee8c6dba03439f661b0b98d3181dfecd1a122573ec0"
OUT = PLAN.with_suffix(".json.gz")
ROOT = b.ROOT/"line"


def build(mp,m):
    if c.sha(PLAN)!=PIN or m not in (16,20):
        raise ValueError("Line protocol")
    with (timer.splice.splice(m,3) if m==20 else nullcontext()):
        s,mon,src,key,ref,_ = b.build(mp,m,3)
    base,parent = timer.guard.identify(src,key)
    receipt = b.r.stage(base,parent)
    timer.guard.check(base,parent)
    key.update(line=PIN,sampler=c.sha(Path(__file__)),clock16=timer.identity(),parent=receipt[0])
    positions = np.arange(m//4,11*m//4+1)/m
    extra = []
    for centre in (4.75,-4.75):
        for x in centre+1.5-positions:
            for y in (.312,-.312):
                region = mp.FluxRegion(center=mp.Vector3(x,y),size=mp.Vector3(0,.125,.125),direction=mp.X)
                idx = 100+len(extra)
                mon[idx] = s.add_flux(1/1.55,.04,3,region,decimation_factor=1)
                extra.append(idx)
    return s,mon,key,ref,base,receipt[1],extra,positions


def sample(m,acquire=False):
    mp = c.solver()
    mp.verbosity(0)
    s,mon,key,ref,base,steps,extra,positions = build(mp,m)
    folder = ROOT/str(m)
    folder.mkdir(exist_ok=True,parents=True)
    record,raw = folder/"stage.json",folder/"fields.npz"
    if acquire and not record.exists():
        s.load_minus_flux_data(mon[3],b.incident(ref,m))

        class Fixed:
            def __getattr__(self,name):
                return getattr(s,name)

            def run(self,*args,until):
                s.run(*args,until=lambda sim:sim.timestep()>=steps)

        stage = timer.clock(mp,Fixed(),mon,folder,key)
        c.native.atomic_archive(raw,**c.data(s,mon))
        c.native.atomic_json(record,dict(key=key,stage=stage,raw=c.sha(raw),
            cpu=sorted(os.sched_getaffinity(0)),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    a = c.read(record)
    if (a["key"]!=key or a["stage"]["steps"]!=steps or len(a["cpu"])!=1
            or a["raw"]!=c.sha(raw) or a["stage"]["timer"]!=timer.identity()):
        raise ValueError("Measurement")
    with np.load(base/"fields.npz") as old,np.load(raw) as new:
        if len(old.files)!=52 or len(new.files)!=2*len(mon):
            raise ValueError("Monitor count")
        c.restore(s,mon,new)
        identical = sum(old[k].tobytes()==new[k].tobytes() for k in old.files)
    means = np.array([[[s.get_dft_array(mon[i],h,j).mean() for j in range(3)] for h in (mp.Ey,mp.Hz)]
                      for i in extra]).reshape(2,len(positions),2,2,3)
    s.reset_meep()
    if not np.isfinite(means).all():
        raise ValueError("Nonfinite line")
    lines = folder/"lines.npz"
    if acquire and not lines.exists():
        c.native.atomic_archive(lines,means=means,positions=positions)
    with np.load(lines) as data:
        np.testing.assert_array_equal(data["means"],means)
        np.testing.assert_array_equal(data["positions"],positions)
    h = a["stage"]
    row = dict(receipt=c.sha(record),raw=a["raw"],samples=c.sha(lines),steps=steps,same=identical,
               settled=bool(c.parent.settled(h,m)),peak=a["peak"],resumes=h["resumes"],end=h["history"][-2:])
    return row


def fit(x,values,k0,nmain,nextra,neven):
    if (x.ndim!=1 or values.shape!=x.shape or not np.isfinite([x,values]).all() or
            not np.all(np.diff(x)>0) or not 0<nextra<neven or k0<=0):
        raise ValueError("Spectrum")
    if min(np.linalg.norm(values[i::2]) for i in (0,1))==0:
        raise ValueError("Dark line")
    def error(rates):
        a = np.exp(1j*np.outer(x,np.ravel([[v,-v] for v in rates])))
        coeff,_,rank,sv = np.linalg.lstsq(a[::2],values[::2],rcond=None)
        if rank!=a.shape[1] or sv[0]/sv[-1]>=1e6:
            raise ValueError("Singular wave basis")
        delta = a@coeff-values
        train,test = [float(np.linalg.norm(delta[j::2])/np.linalg.norm(values[j::2])) for j in (0,1)]
        return train,test,coeff
    base = nmain*k0
    single = error([base])[1]
    _,two,coeff = error([base,nextra*k0])
    fixed = error([base,neven*k0-np.pi])[1]
    if not abs(coeff[0])>0:
        raise ValueError("Missing forward mode")
    fraction = float(abs(coeff[2]/coeff[0]))
    # Only training errors enter this search.
    grid = np.arange(1450,int(np.floor((neven-.05)*1000))+1)/1000.
    best = float(grid[np.argmin([error([base,rate*k0])[0] for rate in grid])])
    phase = float((x[-1]-x[0])*k0*(best-nextra))
    passed = two<=.06 and two<fixed and 2*two<=single and fraction>=.02 and abs(phase)<=.12
    return [single,two,fixed,fraction,best,phase,bool(passed)]


def score(m):
    key = str(m)
    folder = ROOT/key
    record = sample(m)
    bands = modes.rates(m)["bands"]
    rates = []
    for _,rows in bands:
        even,odd = [[z[0] for z in rows if z[1]==sign] for sign in (1,-1)]
        rates.append([even[0],odd[0],even[1]])
    f = c.model()["frequency_per_um"]
    with np.load(folder/"lines.npz") as data:
        means,x = data["means"],data["positions"]
    results = []
    for parity in (0,1):
        z = means[:,:,0]+(-1)**parity*means[:,:,1]
        cases = []
        for half in range(2):
            for field in range(2):
                for i,freq in enumerate(f):
                    n = rates[i]
                    cases.append(fit(x,z[half,:,field,i],2*np.pi*freq,n[parity],n[2],n[0]))
        results.append(cases)
    return dict(record,rates=rates,rows=results,passes=[sum(r[-1] for r in v) for v in results])


if __name__=="__main__":
    if sys.argv[1]=="acquire":
        print(sample(int(sys.argv[2]),True))
    elif sys.argv[1:] in (["write"],["check"]):
        runs = [score(m) for m in (16,20)]
        support = (all(v["same"]==52 and v["settled"] and v["passes"][0]==12 for v in runs)
                   and sum(v["passes"][1] for v in runs)<24)
        data = encoded(dict(plan=PIN,worker=c.sha(Path(__file__)),runs=runs,supported=support,
            order="Meshes 16,20. Even then odd. Coupler, Ey/Hz, frequency. Relative held L2 for "
                  "fundamental only, extra, fixed pi. Forward amplitude ratio, fitted index, "
                  "signed 2.5 um rate error rad, pass. Rate columns even, odd, extra."))
        if sys.argv[1]=="write":
            with OUT.open("xb") as f:
                f.write(data)
        if data!=OUT.read_bytes():
            raise ValueError("Line audit")
        print(c.sha(OUT),support,[r["passes"] for r in runs])
    else:
        raise ValueError("Expected acquire, write or check")
