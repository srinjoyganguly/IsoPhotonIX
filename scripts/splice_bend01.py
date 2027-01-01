"""Lossless indexing on the short central straight for the 3 µm case."""
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np
from scripts import bend01 as b, clock_bend01 as clock, review_bend01 as review

PLAN = b.PLAN.with_name("circuit01-splice.txt")
PIN = "2a763fc77107b39d8f4b690aacc394502ac83226f4519037174d65f954077e19"
standard = b.slide


def slide(v,x,m,L):
    if L!=3 or m not in (20,24,28):
        return standard(v,x,m,L)
    # Same integer shift, but preserve all distinct native round-off patterns
    # discarded by clamping at x=0. Only assign complete slices from the guide.
    i = np.arange(len(x))
    step = b.translate(x,L)*m
    np.testing.assert_array_equal(step,step.astype(int))
    f,r = i-step.astype(int),i+step.astype(int)
    for left in (-9.5,-4.75,0.,4.75):
        j = i[(x>left)&(x<left+4.75)]
        for a in (f,r):
            a[j] = np.clip(a[j],j[0],j[-1])
    old = i[abs(x)<=.75-1/m]
    short = i[abs(x)<=.25-1/m]
    np.testing.assert_array_equal(v[old],v[old[::-1]])
    if np.max(np.ptp(v[old],axis=0))>1e-15:
        raise ValueError("Variable central section")
    keep = {}
    destinations = iter(short[x[short]>=0])
    for a in old[x[old]>=0]:
        sample = v[a].tobytes()
        if sample not in keep:
            j = next(destinations)
            mirror = short[-1]-(j-short[0])
            f[j] = f[mirror] = a
            keep[sample] = j
    for a in old:
        r[a] = keep[v[a].tobytes()]
    shifted = v[f]
    np.testing.assert_array_equal(shifted[short],shifted[short[::-1]])
    np.testing.assert_array_equal(shifted[r],v)
    return shifted


@contextmanager
def splice(m,L):
    """Select this indexer in one serial worker while keeping the forecast frozen."""
    if b.c.sha(PLAN)!=PIN or L!=3 or m not in (20,24,28) or b.slide is not standard:
        raise ValueError("Wrong splice")
    build = b.build
    def registered(mp,mesh,length):
        if (mesh,length)!=(m,L):
            raise ValueError("Case changed")
        result = build(mp,mesh,length)
        result[3].update(splice=PIN,indexer=b.c.sha(Path(__file__)))
        return result
    try:
        b.slide,b.build = slide,registered
        yield
    finally:
        b.slide,b.build = standard,build


if __name__=="__main__":
    action,mesh = sys.argv[1:]
    m = int(mesh)
    with splice(m,3):
        if action=="run":
            clock.acquire(m,3)
        elif action in ("acquire","replay"):
            mp = b.c.solver()
            mp.verbosity(0)
            review.single(mp,m,3,write=action=="acquire")
        else:
            raise ValueError(action)
