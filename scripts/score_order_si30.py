"""Score the frozen synthetic material orders on 64 new wavelengths."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import order_si30 as o

m,s = o.m,o.b.s
FRESH = (14515625+31250*np.arange(64))/1e7
PIN = "ee7f412c5939ed88700f141831dca5a8babcaefb1993e35947ac1584b141ab0b"


def read():
    path = o.PLAN.with_name("order-si30-design.json.gz")
    d = json.loads(gzip.decompress(path.read_bytes()))
    if (m.sha(path)!=PIN or d["script"]!=m.sha(o.__file__)
            or d["base"]!=m.sha(m.__file__) or d["plan"]!=m.sha(o.PLAN)):
        raise ValueError("Unregistered choices")
    return d["designs"]


def process(n,d,noise):
    x = d+noise
    box = ((x>=.06)&(x<=.32)).all(1)
    cap = x.sum(1)<=m.CAP
    ok = []
    for t,p in ((0,0),(45,0),(45,1),(22.5,0),(22.5,1)):
        R,T = m.matrix(n,x,FRESH,t,p)
        np.testing.assert_allclose(R+T,1,atol=1e-11,rtol=0)
        ok.append(R.max(1)<=.02)
    normal = box&ok[0]
    final = cap&box&np.all(ok,0)
    return dict(box=int(box.sum()),cap=int(cap.sum()),normal=int(normal.sum()),
                channels=[int(a.sum()) for a in ok],joint=int(final.sum()),
                lower=s.lower(int(final.sum())))


def evaluate():
    _,w,_ = m.inputs()
    draws = np.random.Generator(np.random.PCG64(84236)).standard_normal((8192,4))
    rows = []
    for rec in read():
        n,d = [np.array(rec[k]) for k in ("index","d")]
        means = np.stack([m.means(n,d,a) for a in (w,FRESH)])
        checks = np.maximum(m.audit(n,d+o.stresses(),w),m.audit(n,[d],FRESH))
        shared = process(n,d,.003*draws[:,:1]+.002*draws[:,1:])
        independent = process(n,d,m.NOISE*draws[:,1:])
        valid = (np.all(checks<=[1e-11,1e-11,2e-6,2e-7]) and np.max(abs(d-m.project(d)))<=1e-12)
        passed = valid and np.all(means<=m.LIMITS) and min(shared["lower"],independent["lower"])>=.98
        rows.append(dict(means=means.tolist(),checks=checks.tolist(),valid=bool(valid),
                         shared=shared,independent=independent,passed=bool(passed)))
    return dict(script=m.sha(__file__),design=PIN,numpy=np.__version__,draws=s.N,
                order="Design order. Train then fresh 0 and 45 mean. Counts by 0,45 TE/TM,22.5 TE/TM.",
                rows=rows,passed=rows[0]["passed"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    m.save(p.parse_args().output,evaluate())
