"""Measure the sampling pitch directly from installed eigenmode amplitudes."""
import hashlib
import sys
from unittest.mock import patch

import numpy as np

from scripts import review_weakcut30 as v
from scripts.review_weakcut30 import a,m,q

PLAN=m.DOC/"vector-eme-weakpitch30-plan.json"
ROOT=m.ROOT/"pitch"
CASES=((32,80,5,400),(32,80,6,480),(32,80,6.5,525),(32,80,8,640),
       (40,80,6,480),(32,64,6.5,420),(32,160,6.5,1050),(32,78.75,6.5,512))


def error(lines):
    even=lines[...,::2]
    direct=lines[...,1::2]
    diff=direct-(even+np.roll(even,-1,axis=-1))/2
    return np.linalg.norm(diff,axis=(1,2))/np.linalg.norm(direct,axis=(1,2))


def probe(i,new):
    import meep as mp
    from check_third_meep_source import POLS,joint
    r,h,d,n=CASES[i]
    tests=sorted({n-1,n+1,int(d*h+.5)}-{n})
    p=ROOT/f"{i}.npz"
    marker=ROOT/f"{i}.json"
    original=mp.Simulation.get_eigenmode
    stamp=dict(key=[i,r,h,d,n],plan=m.sha(PLAN),worker=m.sha(__file__))

    def capture(sim,*args,**kw):
        mode=original(sim,*args,**kw)
        if args[3]==1:
            def traces(k):
                axis=d*(np.arange(2*k)/(2*k)-.5)
                return [[[mode.amplitude(mp.Vector3(-1.875,*point(x)),c) for x in axis] for c in POLS]
                        for point in (lambda y:(y,.0625),lambda z:(.1875,z))]
            with p.open("xb") as out:
                np.savez(out,*(traces(k) for k in [n,*tests]))
            m.save(marker,dict(stamp,sha=m.sha(p)))
        return mode

    ids=[]
    if new:
        ROOT.mkdir(exist_ok=True)
    with patch.object(m,"ROOT",ROOT),patch.object(a,"H",(h,)),patch.object(a,"D",(d,)), \
            patch.object(mp.Simulation,"get_eigenmode",capture):
        if new:
            for b in (1,2):
                a.sample(r,h,d,b,True)
        row=v.observe(r,h,d,ids)
        field=a.sample(r,h,d,1)[2]
    if m.read(marker)!=dict(stamp,sha=m.sha(p)):
        raise ValueError("Changed traces")
    ids.append(m.sha(marker))
    with np.load(p) as f:
        good,*bad=[error(f[k]) for k in f.files]
    ok=np.max(good)<=1e-10 and np.min(bad)>1e-8
    repeat=[]
    if d in a.D and h in a.H:
        tag,w,old=a.sample(r,h,d,1)
        ids.append(tag)
        repeat=[abs(row["first"][0]-w[0]),abs(np.vdot(joint(field),joint(old)))]
        ok=ok and repeat[0]<=1e-6 and repeat[1]>=.999999
    return dict(id=hashlib.sha256("".join(ids).encode()).hexdigest(),case=[r,h,d,n],relative=good.tolist(),
                rejected_min=np.min(bad),repeat=repeat,index=row["first"][0],bands=row["bands"],pitch_ok=bool(ok))


if __name__=="__main__":
    if m.read(PLAN)["pins"]!=[m.sha(a.__file__),m.sha(v.__file__)]:
        raise ValueError("Pins")
    a.bind()
    if sys.argv[1]=="review":
        data=dict(rows=[probe(i,False) for i in range(len(CASES))],plan=m.sha(PLAN),worker=m.sha(__file__))
        q.v.archive(data,m.DOC/"vector-eme-weakpitch30.json.gz")
    else:
        print(probe(int(sys.argv[1]),True))
