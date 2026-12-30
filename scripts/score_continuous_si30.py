"""Independently check both index and thickness derivatives and process limits."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import continuous_si30 as c

m = c.m
PIN = "c2e2e66fc0b69926f6bc911f1c2500d06d211b8170c27a199d96578acdf0f6be"
FRESH = (145078125+156250*np.arange(128))/1e8


def read():
    path = c.PLAN.with_name("continuous-si30-design.json.gz")
    d = json.loads(gzip.decompress(path.read_bytes()))
    if m.sha(path)!=PIN or d["script"]!=m.sha(c.__file__) or d["protocol"]!=m.sha(c.PLAN):
        raise ValueError("Unregistered solution")
    return d


def split(x):
    return np.r_[1.,x[:3],3.48],x[3:]


def audit(x,w):
    err = []
    for t,p in c.CHANNELS:
        power,grad = c.response(x,w,t,p)
        def independent(z):
            n,d = split(z)
            return m.matrix(n,d+c.NOISE,w,t,p)
        R,T = independent(x)
        def derivative(h):
            ref = [(independent(x+e)[0]-independent(x-e)[0])/(2*h) for e in np.eye(6)*h]
            return np.max(abs(np.stack(ref,axis=-1)-grad),axis=(0,1))
        err.append([np.max(abs(R-power)),np.max(abs(R+T-1)),*derivative(1e-5),*derivative(2.5e-6)])
    return np.max(err,0)


def process(x,noise):
    n,d = split(x)
    outcomes = []
    for section in np.array_split(d+noise,16):
        box = ((section>=.06)&(section<=.32)).all(1)
        cap = section.sum(1)<=m.CAP
        hit = [box,cap]
        for t,p in [*c.CHANNELS,(22.5,False),(22.5,True)]:
            R,T = m.matrix(n,section,FRESH,t,p)
            np.testing.assert_allclose(R+T,1,atol=1e-11,rtol=0)
            hit.append(R.max(1)<=.02)
        outcomes.append(np.stack(hit,1))
    return np.vstack(outcomes)


def verify():
    data = read()
    chosen = np.array(data["solution"]["x"][:6])
    designs = [chosen,*c.controls()]
    w = m.inputs()[1]
    draws = np.random.Generator(np.random.PCG64(84237)).standard_normal((8192,4))
    rows = []
    baseline = []
    for x in designs:
        n,d = split(x)
        means = np.stack([m.means(n,d,band) for band in (w,FRESH)])
        checks = audit(x,w)
        laws = []
        for j,noise in enumerate([.003*draws[:,:1]+.002*draws[:,1:],m.NOISE*draws[:,1:]]):
            passed = process(x,noise)
            hit = passed.all(1)
            if not rows:
                baseline.append(hit)
            count = int(hit.sum())
            laws.append(dict(counts=passed.sum(0).tolist(),joint=count,lower=c.old.s.lower(count),
                             gain=int(np.sum(hit&~baseline[j])),loss=int(np.sum(~hit&baseline[j]))))
        valid = np.all(checks<=[1e-11,1e-11,*[2e-6]*6,*[2e-7]*6])
        good = valid and np.all(means<=m.LIMITS) and min(v["lower"] for v in laws)>=.98
        rows.append(dict(means=means.tolist(),checks=checks.tolist(),valid=bool(valid),
                         laws=laws,passed=bool(good)))
    return dict(script=m.sha(__file__),design=PIN,numpy=np.__version__,draws=8192,passed=rows[0]["passed"],
                order="Continuous choice, prior stress, prior nominal. Means train then fresh, 0 and 45 deg. "
                      "Errors R, conservation, n1..3 d1..3 at each step. Shared then independent counts for "
                      "box, cap, 0, 45 TE/TM, 22.5 TE/TM separately. Paired gain/loss vs first row.",rows=rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    m.save(p.parse_args().output,verify())
