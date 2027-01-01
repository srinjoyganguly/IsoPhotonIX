"""Analyse unchanged and enlarged normalisations after moving all PML boundaries."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import clearance_mat01 as c, review_aperture_mat01 as q

f,o = c.f,q.old
LABELS = ("flux","offset")


def read(root,r,case):
    folder = root/f"r{r}-{case}"
    path = folder/"run.json"
    info = json.loads(path.read_bytes())
    want = dict(c.stamp(case=="loaded",r),pilots=c.verified(root),data=f.sha(folder/"data.npz"),
                steps=2*r*320.25)
    if any(info[k]!=v for k,v in want.items()) or len(info["cpu"])!=1:
        raise ValueError("Changed observation")
    if info["start"] or info["resume"]:
        headers = [h for h in folder.glob(f"{info['start']}-*/state.json") if f.sha(h)==info["resume"]]
        if len(headers)!=1:
            raise ValueError("Missing restart")
        header = headers[0]
        files = json.loads(header.read_bytes())["files"]
        if any(f.sha(header.with_name(k))!=files[k] for k in ("trace.npy","fields.h5")):
            raise ValueError("Changed restart")
    with np.load(folder/"data.npz") as packet:
        rows = packet["rows"]
    np.testing.assert_array_equal(rows[:,0],np.arange(1283)/8)
    np.testing.assert_allclose(c.validate(rows),info["partition"],atol=1e-14,rtol=0)
    return rows,f.sha(path),max(info["partition"])


def integrals(rows):
    central = rows[:,:13]
    outside = np.column_stack((rows[:,:4],rows[:,13:22]))
    windows = [[o.integrate(trace,t) for t in q.STARTS] for trace in (central,outside)]
    rates = []
    for t,ref in zip(q.STARTS,windows[0],strict=True):
        segment = rows[8*t:8*t+801,22:].reshape(801,4,6)
        signed = 2*np.trapezoid(segment,dx=.125,axis=0)/ref["storage_integral"]
        np.testing.assert_allclose(signed[1,0],ref["aperture"],atol=1e-14,rtol=1e-12)
        rates.append(signed)
    other = [[v[k] for k in ("total","aperture","log_rate")] for group in windows for v in group]
    all_values = np.array(other).reshape(2,3,3)
    errors = np.array([[v["errors"] for v in group] for group in windows])
    return np.array(rates),all_values,errors,all(v["passed"] for group in windows for v in group)


def offsets(report,rates,aperture,base):
    mask = q.decisions(rates[:,:,:2],report)
    counts = mask.sum((0,2)).reshape(4,2)
    alternate = int(q.decisions(aperture,report).sum())
    previous = np.isfinite(base)&np.isfinite(report)
    stable = previous&(base>0)&(abs(report-base)<=.1*base)
    return dict(agreements=counts,expanded=alternate,both_available=int(previous.sum()),
                stable=int(stable.sum()),passed=bool(stable.all() and alternate==24
                and np.all(counts[:,1]==24)))


def mesh(root,r):
    spec = json.loads(c.a.PLAN.read_bytes())
    samples,ids,errors = zip(*(read(root,r,case) for case in c.a.RING))
    rates,values,quality,flags = zip(*(integrals(data) for data in samples))
    delta = rates[1]-rates[0]
    energy = values[1]-values[0]
    pole_tests,branches = {},{}
    old = None
    for label in LABELS:
        original = c.a.PLAN.with_name(label+"-si30.json.gz")
        if f.sha(original)!=spec[label]:
            raise ValueError("Old report changed")
        prior = json.loads(gzip.decompress(original.read_bytes()))
        base = q.archived(label,prior,r)
        increments = prior["meshes"][str(r)]["increments"]
        if old is not None and increments!=old:
            raise ValueError("The old estimators use different flux monitors")
        old = increments
        status,fits,_ = zip(*(o.o.stage(v[:,:13].copy(),label=="offset") for v in samples))
        branches[label] = fits
        increment = (fits[1]-fits[0])[:,:,1].reshape(3,8)
        result = offsets(increment,delta,energy[1,:,1],base)
        pole_tests[label] = dict(result,previous=prior["passed"],stages=status,available=int(np.isfinite(increment).sum()),
                                 extrema=[np.nanmin(increment),np.nanmax(increment)])
    shift = abs(energy[0,:,:2]/np.stack([old["total"],old["aperture"]],axis=1)-1)
    drift = abs(delta[:,:,:2]/delta[:,1:2,:2]-1)
    control = all(flags) and max(errors)<=1e-10
    passed = (control and np.all(shift<=.1) and np.all(drift<=.05) and np.all(delta[:,:,:2]>0)
              and np.all(energy[:,:,:2]>0) and all(v["passed"] and all(s["passed"] for s in v["stages"])
              for v in pole_tests.values()))
    return dict(receipts=ids,partition=errors,quality=quality,checks=flags,delta=delta,energy=energy,
                shift=shift,drift=drift,poles=pole_tests,passed=bool(passed)),branches


def run(root):
    plan = json.loads(c.PLAN.read_bytes())
    for k,worker in (("aperture",q),("review",o),("offset",o.o),("poles",o.p)):
        if f.sha(worker.__file__)!=plan[k]:
            raise ValueError("Estimator changed")
    results,branches = zip(*(mesh(root,r) for r in (24,32)))
    matching = {k:o.compare(branches[0][k],branches[1][k]) for k in LABELS}
    def apertures(case):
        return np.column_stack((case["delta"][:,:,:2].reshape(3,8),case["energy"][1,:,1]))
    sensitivity = abs(apertures(results[0])/apertures(results[1])-1)
    passed = (all(v["passed"] for v in results) and np.all(sensitivity<=.10)
              and all(list(k.values())==[48]*4+[24] for k in matching.values()))
    previous = all(v["previous"] for r in results for v in r["poles"].values())
    return dict(code=f.sha(__file__),plan=c.PIN,measure=f.sha(c.__file__),meshes=results,
                matching=matching,sensitivity=sensitivity,control_pass=bool(passed),
                passed=bool(passed and previous))


if __name__=="__main__":
    raw = json.dumps(run(Path(sys.argv[1])),allow_nan=False,separators=(",",":"),default=lambda x:x.tolist())
    with Path(sys.argv[2]).open("xb") as out:
        out.write(gzip.compress(raw.encode(),mtime=0))
