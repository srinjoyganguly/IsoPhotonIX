"""Probe the earlier triplet on native detector observations, preserving every load."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import review_native_mat01 as m, triplet_si30 as t

n,f = m.n,m.f
PLAN = n.PLAN.with_name("third-mat01-plan.json")
PIN = "60dabdb285aabb5c40daeab473518255cdf62d06ab645faf527e835d46e89eac"


def estimate(rows,g,start,lines):
    # The native quadratic calculation takes columns 0 and 1 as the primary pair.
    # Keep the middle frequency throughout. Do not select branches by residual.
    rates,view = m.trial((rows,g),start,lines[[1,0,2]])
    basis = t.basis(rows[:,0]-start,lines)
    ids = (n.T*8).astype(int)
    transfer = np.linalg.lstsq(basis[ids],np.eye(len(ids)),rcond=None)[0]
    v = basis[:160]@transfer
    prediction = np.c_[v@rows[ids,1:4],m.form(v,g)]
    truth = rows[:160,1:]
    def norm(a):
        return np.linalg.norm(a.reshape(2,80,-1),axis=1)
    early = norm(prediction-truth)/norm(truth)
    ok = view["ok"] and np.min(lines[:,1])>0 and np.max(early)<=.05
    return rates,dict(view,poles=lines,early=early,valid=bool(ok))


def score(root,d,r):
    original = m.mesh(root,d,r,True)
    observations = []
    stages = []
    primary = []
    for case in n.c.a.RING:
        rows = m.q.read(root,r,case)[0]
        g = n.read(d,r,case)[0]
        stage,pairs,trial = t.stage(rows[:,:13])
        primary.append(pairs)
        stages.append(stage)
        records = []
        for j,v in enumerate(trial):
            if not v["valid"]:
                records.append(dict(solver=v,valid=False))
                continue
            start = 20*(1+j//8)
            rates,view = estimate(rows,g,start,np.array(v["lines"]))
            records.append(dict(view,solver=v,rates=rates))
        observations.append(records)
    windows = []
    for a,b,ref in zip(*observations,original["scores"],strict=True):
        if not (ref and a["solver"]["valid"] and b["solver"]["valid"]):
            windows.append(None)
            continue
        rates,average = b["rates"]-a["rates"]
        pole = b["poles"][1,1]-a["poles"][1,1]
        agreement = (pole>0)&(abs(rates-pole)<=.1*pole)
        stable = (rates>0)&(average>0)&(abs(rates-average)<=.05*average)
        x = rates[2:10].reshape(4,2)
        planes = abs(x-x[1])<=.05*x[1]
        shift = rates[2:]-ref["original"][2:]
        gap = pole-ref["original"][2:]
        share = [(gap*shift>0)&(abs(gap-shift)<=p*abs(gap)) for p in (.2,.1,0)]
        ok = a["valid"] and b["valid"] and stable.all() and agreement.all() and planes.all()
        windows.append(dict(pole=pole,increment=rates,average=average,agrees=agreement,share=share,
                            stable=stable,planes=planes,shift=shift,ok=bool(ok),
                            original=ref["original"],earlier=ref["increment"],
                            observations=[a,b]))
    summary = m.counts(dict(scores=windows))
    for w in windows:
        if w:
            w.pop("observations")
    fields = []
    for group in observations:
        available = [x for x in group if x["solver"]["valid"]]
        tests = []
        for x in available:
            a,b = x["early"]
            tests.append([np.max(k)<=.05 for k in (x["train"],x["held"],a,b)]+
                         [min(x["poles"][:,1])>0,x["valid"]])
        fields.append(np.sum(tests,axis=0) if tests else np.zeros(6,int))
    earlier = m.counts(original)
    summary.update(fields=fields,baseline=earlier["counts"])
    details = dict(stages=stages,cases=observations,windows=windows,inputs=original["inputs"])
    summary["fail"] = [v["fail"] for v in stages]
    summary["initial"] = [v["early"] for v in stages]
    summary["adjacent"] = stages[0]["adjacent"]
    return details,summary,np.array(primary)


def run(root,d,file):
    spec = json.loads(PLAN.read_bytes())
    prior = t.PLAN.with_name("triplet-si30.json.gz")
    if (f.sha(PLAN)!=PIN or f.sha(prior)!=spec["previous"] or f.sha(t.__file__)!=spec["triplet"]
            or f.sha(t.p.prior.__file__)!=spec["mesh"] or f.sha(m.__file__)!=spec["native"]
            or f.sha(t.PLAN)!=json.loads(gzip.decompress(prior.read_bytes()))["plan"]):
        raise ValueError("Changed references")
    previous = m.q.run(root)["passed"] and json.loads(gzip.decompress(prior.read_bytes()))["passed"]
    records,checks,primary = zip(*(score(root,d,r) for r in (24,32)))
    with file.open("xb") as out:
        out.write(m.encode(records))
    match = m.q.o.compare(*primary)
    stable,repeat = np.zeros(11,int),np.zeros(9,int)
    for a,b in zip(*(v["windows"] for v in records),strict=True):
        if a and b:
            x,y = a["increment"],b["increment"]
            stable += (x>0)&(y>0)&(abs(x-y)<=.1*y)
            x,y = a["shift"],b["shift"]
            repeat += (y!=0)&(abs(x-y)<=.1*abs(y))
    ok = (np.all(stable==24) and list(match.values())==[48]*4+[24]
          and all(v["passed"]==24 and not any(v["fail"]) and all(v["initial"])
                  and v["adjacent"] for v in checks))
    supported = np.array([np.all(np.broadcast_to(v["share"],(3,9))==24,axis=1) for v in checks]).all(axis=0)
    attribution = supported & np.all(repeat==24) & ok
    return dict(code=f.sha(__file__),plan=PIN,data=f.sha(file),checks=checks,match=match,
                attribution=attribution,
                mesh=stable,repeat=repeat,diagnostic=bool(ok),passed=bool(ok and previous))


if __name__=="__main__":
    report = run(*map(Path,sys.argv[1:4]))
    with Path(sys.argv[4]).open("xb") as stream:
        stream.write(m.encode(report))
