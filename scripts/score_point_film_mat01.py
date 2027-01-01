"""Preserve every zero trace and score the independently repeated plane observation."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scripts import point_film_mat01 as p
from scripts import time_film_mat01 as live
m,s,f = p.m,p.s,p.f
PLANE = np.array([-1.5,1.5])


def original(root,t,r,j):
    folder = root/"refinement"/f"t{t}-r{r}"
    raw = folder/"signals.npz"
    meta = json.loads((folder/"run.json").read_bytes())
    key = dict(mesh=r,temp=t,sha=f.sha(raw),reversal=m.PIN,code=f.sha(m.__file__),library=f.LIBRARY)
    if any(meta[k]!=v for k,v in key.items()) or len(meta["cpu"])!=1:
        raise ValueError("Changed primary signal")
    with np.load(raw) as rows:
        values = {k:rows[k] for k in rows.files}
    h = key["sha"]
    if j:
        path = root/"shift"/f"r{r}-{j}"
        raw = path/"shift.npz"
        h = f.sha(raw)
        if json.loads((path/"run.json").read_bytes())!=dict(r=r,j=j,code=f.sha(s.__file__),sha=h):
            raise ValueError("Different shift")
        with np.load(raw) as data:
            for k in ("early","late","power"):
                values[k][1] = data[k]
    return h,values


def integral(root,r,j,centre=None):
    path = root/"monitor"/f"time{r}-{j}"
    h = f.sha(path/"live.npz")
    if json.loads((path/"run.json").read_bytes())!=dict(live.key(r,j),sha=h):
        raise ValueError("Changed time integral")
    with np.load(path/"live.npz") as q:
        span = q["span"]
        n = span.shape[-1]
        if n not in (3,5) or span.shape!=(2,2,2,9,n):
            raise ValueError("Ambiguous centre")
        if centre is not None:
            with np.load(root/"monitor"/f"r{r}-{j}"/"traces.npz") as old:
                for k in old.files:
                    np.testing.assert_array_equal(q[k],old[k])
            np.testing.assert_array_equal(centre,span[...,n//2])
        centre = span[...,n//2]
        np.testing.assert_allclose(q["z"][...,n//2],[PLANE,PLANE],rtol=0,atol=1e-12)
        diff = abs(q["integral"]-centre).max()/abs(centre).max()
        meta = dict(sha=h,n=n,error=diff,passed=bool(diff<=1e-10))
        obs = dict(early=centre[:,0],late=centre[:,1],power=q["power"])
        pt = q["point"][...,0]
        return meta,obs,dict(obs,early=pt[:,0],late=pt[:,1])


def control(root,r,j,raw):
    path = root/"monitor"/f"r{r}-{j}"
    digest = f.sha(path/"traces.npz")
    key = dict(p.key(r,j),sha=digest)
    if json.loads((path/"run.json").read_bytes())!=key:
        raise ValueError("Different control")
    with np.load(path/"traces.npz") as d:
        direct = d["point"][...,0]
        np.testing.assert_array_equal(d["steps"],raw["steps"])
        np.testing.assert_array_equal(direct,np.stack([raw["early"],raw["late"]],axis=1))
        balance = abs(d["power"]-raw["power"]).max()
        span,z = d["span"],d["z"]
        if span.shape!=(*direct.shape,4-r%2) or z.shape!=(2,2,4-r%2):
            raise ValueError("Invalid stencil")
        if r%2:
            centre,positions = span[...,1],z[...,1]
            count = d["yee"].shape[-1]
            compare = d["yee"].mean(-1) if count==2 else None
        else:
            centre,positions,compare = span[...,1:3].mean(-1),z[...,1:3].mean(-1),direct
    np.testing.assert_allclose(positions,np.array([PLANE,PLANE]),rtol=0,atol=1e-12)
    agreement = None if compare is None else abs(centre-compare).max()/abs(centre).max()
    ok = balance<=1e-10 and agreement is not None and agreement<=1e-10
    result = dict(sha=digest,flux_change=balance,disagreement=agreement,passed=bool(ok))
    if r%2:
        result.update(nodes=count,integral=integral(root,r,j,centre)[0])
    return result,dict(raw,early=centre[:,0],late=centre[:,1])


def assess(raw,wave,goal,prediction,offset):
    early,late,power = [raw[k] for k in ("early","late","power")]
    if any(v.shape!=(2,2,9) or not np.isfinite(v).all() for v in (early,late,power)):
        raise ValueError("Invalid raw signal")
    if not np.any(late) and not np.any(early):
        return dict(available=0,zero=True,valid=0,reference_flux_min=power[0].min()),None
    ref = abs(late[0])
    if not np.all(ref>0):
        raise ValueError("Partial reference")
    drift = (abs(late-early)/ref).max(axis=(0,1))
    valid = ((ref>1e-3*ref.max(axis=1)[:,None]).all(axis=0)&(drift<=1e-5)&(power[0]>0).all(axis=0))
    obs = m.ratios(wave,late)
    wrong = abs(obs[0]-goal[3])
    obs[0] *= np.exp(-4j*np.pi*offset/wave)
    residual = abs(m.p.observable(obs)-goal)
    expected = abs(m.p.observable(prediction)-goal)
    flux = power[1]/power[0]*np.array([[-1],[1]])
    info = dict(available=9,valid=valid.sum(),drift=drift.max(),yee=abs(obs-prediction).max(),
                maximum=residual.max(1),within=(residual<.002).sum(1),
                mismatch=((residual<.002)!=(expected<.002)).sum(),
                flux=abs(flux-abs(obs)**2).max())
    if offset:
        info.update(nominal=wrong.max(),nominal_pass=(wrong<.002).sum())
    return info,residual


def review(root):
    shifted = s.load(root/"shift")
    previous = s.PLAN.with_name("shift-film-mat01-forecast.json")
    if f.sha(root/"shift/forecast.npy")!=json.loads(previous.read_bytes())["sha"]:
        raise ValueError("Frozen predictions")
    ref = root/"product/r320/arrays.npz"
    if f.sha(ref)!=m.p.plan()["reference"]:
        raise ValueError("Application control")
    cases,improved = [],{}
    for t in m.p.TEMPERATURES:
        cfg,data = m.inputs(root/"refinement",t)
        goal = m.p.observable(data["exact"])
        trials = [(r,0) for r in cfg["summary"]["selected"]]
        if t==45:
            trials += [(r,j) for r in s.GRID for j in (1,2)]
            trials.append((149,0))
        delta = {}
        for r,j in trials:
            if r==149:
                extra,repeat,raw = integral(root,r,j)
                h = extra["sha"]
            else:
                h,raw = original(root,t,r,j)
            pred = (shifted[s.GRID.index(r),j] if j else data["prediction"][r-data["steps"][0]])
            args = (data["wave"],goal,pred,s.PLACEMENT[j]/r)
            old,residual = assess(raw,*args)
            output = dict(temp=t,r=r,j=j,original=h,raw=old)
            if r==149:
                output.update(challenge=extra,repeat=assess(repeat,*args)[0])
            if (t,r,j)==(45,320,0):
                with np.load(ref) as prior:
                    expected = np.array([prior["r"],prior["t"]])
                old["replay"] = abs(expected-m.ratios(data["wave"],raw["late"])).max()
            if t==45 and (r,j) in p.CASES:
                test,repeat = control(root,r,j,raw)
                new,_ = assess(repeat,*args)
                output.update(control=test,repeat=new)
            if j==0 and r in m.p.MESHES:
                delta[r] = residual
            cases.append(output)
        improved[t] = [(delta[b]<delta[a]).sum(1) for a,b in zip(m.p.MESHES,m.p.MESHES[1:])]
    return dict(plan=p.PIN,supplement=live.PIN,script=f.sha(__file__),worker=f.sha(p.__file__),
                integrator=f.sha(live.__file__),cases=cases,improved=improved)


if __name__=="__main__":
    rec = review(Path(sys.argv[1]))
    txt = json.dumps(rec,separators=(",",":"),allow_nan=False,default=lambda x:x.tolist())
    with Path(sys.argv[2]).open("xb") as out:
        out.write(gzip.compress(txt.encode(),mtime=0))
