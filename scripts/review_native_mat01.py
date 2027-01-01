"""Withheld waveform checks and lower-line flux tests using native polarisation."""
from itertools import product
from pathlib import Path
import gzip
import json
import sys

import numpy as np

from scripts import native_mat01 as n

q,f = n.q,n.f
GATES = np.array([.1,.1,.01,.05])


def rates(v):
    if not (v[0]>0 and v[9]>0):
        raise ArithmeticError("Storage")
    small = 2*v[18:].reshape(4,6)[:,:2].ravel()/v[0]
    return np.r_[v[1:7].sum()/v[0],v[10:16].sum()/v[9],small,v[16:18].sum()/v[9]]


def form(a,b):
    return np.einsum("ni,nj,ijk->nk",a,a,b,optimize=True)


def trial(bundle,t,lines):
    rows,g = bundle
    x = rows[:,0]-t
    design = np.c_[q.o.p.basis(x,lines),np.ones(len(x))]
    small = (n.T*8).astype(int)
    a = design[small]
    condition = np.linalg.cond(a)
    m = np.linalg.pinv(a)
    h = np.einsum("ai,ijk,bj->abk",m,g,m)
    fields = design@m@rows[small,1:4]
    pred = np.c_[fields,form(design,h)]
    train = (x>=0)&(x<=100)
    held = ((x>100)&(x<=120)) if t<60 else ((x>=-20)&(x<0))
    def errors(i):
        u = rows[i,1:]
        return np.linalg.norm(pred[i]-u,axis=0)/np.linalg.norm(u,axis=0)
    low = form(design[:,:2],h[:2,:2])
    z = np.c_[rows[:,:4],low]
    balance = [q.o.integrate(np.c_[z[:,:4],z[:,k:k+9]],t)
               for k in (4,13)]
    signed = np.trapezoid(low[train],dx=.125,axis=0)
    result = rates(signed)
    mean = rates(h[0,0]+h[1,1])
    checks = dict(condition=condition,train=errors(train),held=errors(held),
                  partition=max(n.c.validate(z)),balance=np.array([b["errors"] for b in balance]))
    np.testing.assert_allclose([b["total"] for b in balance],result[:2],atol=1e-14,rtol=1e-11)
    ok = (condition<10 and checks["partition"]<=1e-10 and all(b["passed"] for b in balance)
          and max(max(checks["train"]),max(checks["held"]))<=.05)
    return np.stack((result,mean)),dict(checks,ok=bool(ok),lines=lines)


def mesh(root,d,r,dc):
    bundles,receipts,poles,base = [],[],[],[]
    for case in n.c.a.RING:
        g,points,meta,h = n.read(d,r,case)
        rows,run,_ = q.read(root,r,case)
        np.testing.assert_array_equal(points,rows[(n.T*8).astype(int)])
        heads = (root/f"r{r}-{case}").glob(f"{480*r}-*/state.json")
        if meta["run"]!=run or not any(f.sha(p)==meta["checkpoint"] for p in heads):
            raise ValueError("Wrong run")
        bundles.append((rows,g))
        base.append([rates(np.trapezoid(rows[j:j+801,4:],dx=.125,axis=0)) for j in (160,320,480)])
        receipts.append(h)
        poles.append(q.o.o.stage(rows[:,:13],dc)[2])
    scores = []
    for j,group,method in product(range(3),range(4),range(2)):
        lines = [x[j]["poles"][group][method] for x in poles]
        if any(v is None for v in lines):
            scores.append(None)
            continue
        pair,details = zip(*(trial(b,20*(j+1),np.array(p)) for b,p in zip(bundles,lines,strict=True)))
        a,b = pair[1]-pair[0]
        inc = lines[1][0][1]-lines[0][0][1]
        stable = (a>0)&(b>0)&(abs(a-b)<=.05*b)
        agree = (inc>0)&(abs(a-inc)<=.1*inc)
        apertures = a[2:10].reshape(4,2)
        drift = abs(apertures-apertures[1])<=.05*apertures[1]
        ok = all(x["ok"] for x in details) and stable.all() and agree.all() and drift.all()
        original = base[1][j]-base[0][j]
        gap = inc-original[2:]
        shift = a[2:]-original[2:]
        share = [(gap*shift>0)&(abs(gap-shift)<=p*abs(gap)) for p in (.2,.1,0)]
        scores.append(dict(observations=details,pole=inc,increment=a,mean=b,stable=stable,
                           share=share,shift=shift,original=original,
                           agrees=agree,planes=drift,ok=bool(ok)))
    return dict(scores=scores,r=r,dc=dc,inputs=receipts)


def counts(row):
    z = [s for s in row["scores"] if s]
    seen = [m for s in z for m in s["observations"]]
    return dict(available=len(z),passed=sum(s["ok"] for s in z),
        counts=[sum(bool(test(m)) for m in seen) for test in (
            lambda x:x["condition"]<10,lambda x:max(x["train"])<=.05,lambda x:max(x["held"])<=.05,
            lambda x:np.all(x["balance"]<=GATES),lambda x:x["ok"])],
        stable=np.sum([s["stable"] for s in z],axis=0),agree=np.sum([s["agrees"] for s in z],axis=0),
        share=np.sum([s["share"] for s in z],axis=0),planes=np.sum([s["planes"] for s in z],axis=0))


def encode(data):
    return gzip.compress(json.dumps(data,separators=(",",":"),allow_nan=False,
                         default=lambda x:x.tolist()).encode(),mtime=0)


def review(root,d,out):
    previous = q.run(root)["passed"]
    for case in n.c.a.RING:
        n.read(d,8,case)
    checks,raw = [],[]
    for dc in (False,True):
        a,b = [mesh(root,d,r,dc) for r in (24,32)]
        raw.extend([a,b])
        stable = np.zeros(11,int)
        repeat = np.zeros(9,int)
        for x,y in zip(a["scores"],b["scores"],strict=True):
            if x and y:
                u,v = x["increment"],y["increment"]
                stable += (u>0)&(v>0)&(abs(u-v)<=.1*v)
                u,v = x["shift"],y["shift"]
                repeat += (v!=0)&(abs(u-v)<=.1*abs(v))
        checks.append(dict(mesh=stable,shift=repeat,coarse=counts(a),fine=counts(b)))
    with out.open("xb") as dest:
        dest.write(encode(raw))
    passed = all(np.all(c["mesh"]==24) and c["coarse"]["passed"]==c["fine"]["passed"]==24 for c in checks)
    return dict(plan=n.PIN,worker=f.sha(n.__file__),code=f.sha(__file__),raw=f.sha(out),
                checks=checks,passed=bool(previous and passed),diagnostic=bool(passed))


if __name__=="__main__":
    result = review(*map(Path,sys.argv[1:4]))
    with Path(sys.argv[4]).open("xb") as out:
        out.write(encode(result))
