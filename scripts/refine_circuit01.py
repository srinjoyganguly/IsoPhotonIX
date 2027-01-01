"""Probe a fixed-index field with inverse iteration on either side of beta²."""
from pathlib import Path
import sys

import numpy as np
from scripts import review_circuit01 as r

y,c = r.y,r.c
PLAN = y.PLAN.with_name("circuit01-residual.txt")
PIN = "b87cf534374988e9c378996c167ab90061dd34b2ce6a99a37f10e541e7197180"
OUT = PLAN.with_suffix(".json.gz")


def refine(axes,eps,e,wave,index):
    from scipy.sparse import eye
    from scipy.sparse.linalg import splu
    beta = index*2*np.pi/wave
    base = r.gauss.reconstruct(*axes,eps,e,beta)[0]
    _,mass,_ = y.rail.operator(*axes,eps,1/(2*np.pi))
    a,_ = y.pencil(*axes,eps,wave)
    start = mass.size-a.shape[0]
    w = np.sqrt(mass[start:])
    u = w*base[start:]
    # A small shift separates the solve from the pole. Preserve the incident
    # vector sign and norm. Leave beta fixed even when the residual is large.
    result = []
    for shift in (.001,-.001):
        lu = splu((a-eye(len(u))*((1+shift)*beta**2)).tocsc())
        t = lu.solve(-shift*beta**2*u)
        del lu
        if not np.isfinite(t).all() or not t@u>0:
            raise ValueError("Lost transverse direction")
        trial = np.r_[base[:start],t/w*(np.linalg.norm(u)/np.linalg.norm(t))]
        z,agreement,_ = r.gauss.reconstruct(*axes,eps,trial,beta)
        result.append((z,agreement))
    f,g = (z for z,_ in result)
    change = max(np.linalg.norm(f-g),np.linalg.norm(f-base),np.linalg.norm(g-base))/np.linalg.norm(base)
    return result,float(change)


def sample(key,write):
    args = y.cases()["y"][int(key[1:])]
    row = y.stage(key,args)
    a,b,eps = y.geometry(args[0],*args[2:])
    with np.load(y.ROOT/(key+".npz")) as data:
        fields = data["E"]
    checks,values = [],[]
    for i,(e,n) in enumerate(zip(fields,row["index"],strict=True)):
        entries,change = refine((a,b),eps,e,args[1],n)
        for z,error in entries:
            good,d = r.field(z,(a,b),args,n,i)
            checks.append(dict(d,agreement=error,change=change,
                               passed=bool(good and error<=1e-10 and change<=1e-8)))
            values.append(z)
    path = y.ROOT/("inverse-"+key+".npz")
    if write and not path.exists():
        c.native.atomic_archive(path,E=np.stack(values))
    with np.load(path) as data:
        np.testing.assert_array_equal(data["E"],values)
    ok = all(z["passed"] for z in checks)
    bounds = {k:max(d[k] for d in checks) for k in ("residual","agreement","change")}
    return dict(bounds,passed=ok,digest=c.sha(path),source=row["sha"],checks=checks)


def review(write):
    if c.sha(PLAN)!=PIN:
        raise ValueError("Refinement plan")
    old = r.b.r.packet("circuit01-conforming")
    if (old["review"]!=c.sha(Path(r.__file__)) or old["gauss"]["plan"]!=r.gauss.PIN
            or old["gauss"]["worker"]!=c.sha(Path(r.gauss.__file__))):
        raise ValueError("Gauss review")
    failed = old["gauss"]["failed"]
    keys = list(dict.fromkeys(["y0","y1","y2"]+[k for k in failed if k.startswith("y")]))
    ok = (old["spread"]<=.0005 and all(not v[2] for v in old["tests"].values())
          and all(k in keys for k in failed))
    rows = {}
    for k in keys:
        rows[k] = sample(k,write)
        print(k,rows[k]["passed"],rows[k]["residual"],flush=True)
    return dict(plan=PIN,worker=c.sha(Path(__file__)),control=c.sha(r.OUT),rows=rows,
                order="Per mode, positive then negative relative shift of 0.001 on beta squared.",
                passed=bool(ok and all(v["passed"] for v in rows.values())))


if __name__=="__main__":
    mode, = sys.argv[1:]
    if mode not in ("write","check"):
        raise ValueError("Expected write or check")
    report = review(mode=="write")
    data = r.b.r.b.encoded(report)
    if mode=="write":
        with OUT.open("xb") as f:
            f.write(data)
    if OUT.read_bytes()!=data:
        raise ValueError("Receipt changed")
    print(c.sha(OUT),report["passed"])
