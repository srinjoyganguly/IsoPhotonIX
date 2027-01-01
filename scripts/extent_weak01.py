"""Move the PEC wall without changing the two prior straight-mode studies."""
import gzip
from hashlib import sha256
import json
import sys
from unittest.mock import patch

import numpy as np
from scripts import guide_weak01 as g

PLAN = "6818b28259bca68a5e48e5c2526852f9d263bcbda0f5abf7a3446294e1433a75"
SIZES = (10,12,14)
LEVELS = g.LEVELS[-3:]


def evaluate(normal,slow,indices,face):
    if normal.shape!=(3,3,2) or slow.shape!=(2,3,2):
        raise ValueError("Incomplete series")
    if not np.isfinite(normal).all() or not np.isfinite(slow).all():
        raise ValueError("Invalid phase")
    first = np.ptp(normal[:1],axis=1)
    last = np.ptp(np.concatenate((normal[1:],slow),axis=1),axis=1)
    spans = np.vstack((first,last))
    growth = slow-normal[1:]
    errors = np.vstack((normal[-1],slow[-1]))-indices
    drift = np.diff(normal,axis=0)
    beta = g.g.K*normal
    lifted = face*np.exp(20j*(beta[...,None]+beta[...,None,:]))
    phase = abs(np.diff(lifted,axis=0)).max(axis=(-1,-2))
    limits = max(abs(v).max() for v in (spans,growth,errors,drift))<=8e-5 and phase.max()<=.02
    return dict(span=spans.tolist(),exterior=growth.tolist(),error=errors.tolist(),
                drift=drift.tolist(),propagation=phase.tolist(),limits=bool(limits))


def study(s,cmd):
    m = s.m
    plan = m.DOC/"extent-weak01.json"
    prior = m.DOC/"guide-weak01.json.gz"
    grid = m.DOC/"vector-eme-weakgrid30.json.gz"
    spec = m.read(plan)
    data = json.loads(gzip.decompress(prior.read_bytes()))
    if (m.sha(plan)!=PLAN or m.sha(prior)!=spec["prior"] or
        spec["protocol"]!=m.sha(m.DOC/"guide-weak01.json") or m.sha(g.__file__)!=spec["worker"] or
        data["passed"] or m.sha(grid)!=data["source"]):
        raise ValueError("Protocol")
    collected = []
    source = g.ROOT.parent/"extent"
    source.mkdir(exist_ok=True)

    def get(r,L,slow):
        def one(w):
            if L==10:
                v = g.case(s,r,w,L,slow,False)
                if {k:x for k,x in v.items() if k!="id"} not in data["cases"]:
                    raise ValueError("Original lead")
            else:
                with patch.object(g,"PLAN",PLAN),patch.object(g,"ROOT",source):
                    v = g.case(s,r,w,L,slow,cmd==str(r))
            print(r,L,slow,w,v["n"],flush=True)
            collected.append(v)
            return v["n"]
        return list(map(one,s.W))

    if cmd!="review":
        r = int(cmd)
        if r not in LEVELS:
            raise ValueError("Mesh")
        for L in SIZES[1:]:
            get(r,L,False)
            if r>=400:
                get(r,L,True)
        return
    normal = np.array([[get(r,L,False) for L in SIZES] for r in LEVELS])
    slow = np.array([[get(r,L,True) for L in SIZES] for r in LEVELS[1:]])
    ref = json.loads(gzip.decompress(grid.read_bytes()))["levels"][-1]
    real,imag = ref["face_common"]
    out = evaluate(normal,slow,np.array(ref["beta"][0])/g.g.K,np.array(real)+1j*np.array(imag))
    digest = sha256("".join(v.pop("id") for v in collected).encode()).hexdigest()
    from scripts.review_weaksolid30 import archive
    archive(dict(plan=PLAN,worker=m.sha(__file__),cases=collected,digest=digest,**out,
                 old=data["errors"][-1][0],passed=out["limits"] and all(v["ok"] for v in collected)),
            m.DOC/"extent-weak01.json.gz")


if __name__=="__main__":
    with g.p.model.session() as (_,s,_,_):
        study(s,sys.argv[1])
