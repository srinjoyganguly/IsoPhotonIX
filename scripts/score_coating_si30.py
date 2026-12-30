"""Evaluate the frozen normal and oblique reflectors on fresh data."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import coating_si30 as m

DESIGN = m.PLAN.with_name("coating-si30-design.json.gz")
PIN = "f61bd8c1c880dfa4619c1d27bdcd4967ed217c039f46de1e81f0421856b860d5"
FRESH = (1453125+6250*np.arange(32))/1e6
N = 8192


def read():
    if m.sha(DESIGN)!=PIN:
        raise ValueError("Design changed")
    d = json.loads(gzip.decompress(DESIGN.read_bytes()))
    if m.sha(m.__file__)!=d["script"] or m.sha(m.PLAN)!=d["protocol"]:
        raise ValueError("Model changed")
    return d


def lower(count):
    z = 1.959963984540054
    return (count+z*z/2-z*np.sqrt(count*(1-count/N)+z*z/4))/(N+z*z)


def process(n,draw):
    box = ((draw>=.06)&(draw<=.32)).all(1)
    cap = draw.sum(1)<=m.CAP
    def passed(theta,tm=False):
        return m.matrix(n,draw,FRESH,theta,tm)[0].max(1)<=.02
    normal = box&passed(0)
    te,tm = passed(45),passed(45,True)
    final = normal&cap&te&tm&passed(22.5)&passed(22.5,True)
    return [int(v.sum()) for v in (box,cap,normal,te,tm,final)]


def score():
    n,w,prior = m.inputs()
    result = read()
    x = np.asarray(result["d"])
    i = result["chosen"]
    np.testing.assert_array_equal(x[-1],prior)
    train = np.asarray(result["means"])
    fresh = m.means(n,x,FRESH)
    intermediate = sum(m.matrix(n,x,FRESH,22.5,b)[0].mean(1) for b in (0,1))/2
    err = m.audit(n,x,FRESH)
    normal = np.random.Generator(np.random.PCG64(84032)).standard_normal((N,4))
    shared = .003*normal[:,:1]+.002*normal[:,1:]
    counts = [[process(n,d+noise) for d in x] for noise in (shared,m.NOISE*normal[:,1:])]
    wilson = [[lower(groups[i][k]) for k in (2,5)] for groups in counts]
    # Positive values mean the refined design loses to its own grid seed.
    delta = [((v[:9]-v[9:18])*m.WEIGHTS).sum(1).tolist() for v in (train,fresh)]
    ratios = [np.max(v/m.LIMITS,1) for v in (train,fresh)]
    flags = dict(numerics=result["valid"] and np.all(err<=[1e-11,1e-11,2e-6,2e-7]),
                 beats_prior=all(v[i]<v[-1] for v in ratios),
                 train=ratios[0][i]<=1,fresh=ratios[1][i]<=1,
                 process=min(z[1] for z in wilson)>=.98)
    return dict(script=m.sha(__file__),design=PIN,numpy=np.__version__,chosen=i,draws=N,
                passed=all(flags.values()),checks={k:bool(v) for k,v in flags.items()},
                maximum_errors=err.tolist(),fresh_0_45=fresh.tolist(),fresh_22_5=intermediate.tolist(),
                train_fresh_scalar_minus_grid=delta,
                order="As in design. Counts for shared then independent. Per row box only, sum only, "
                      "box with normal, 45 TE only, 45 TM only, all criteria including 22.5. "
                      "Wilson lower limits for chosen normal with box and joint.",
                counts=counts,wilson95_lower=wilson)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    m.save(p.parse_args().output,score())
