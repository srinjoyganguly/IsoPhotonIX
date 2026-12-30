"""Project a simplex of common weights onto the 2:1 coordinate."""
import gzip
import json
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from scripts.ring_subbin30 import o,peaks


def interval(rows):
    # lower and upper affine bounds on diagonal weight
    lower,upper=[(0,0)],[(1,-1)]
    for a,b,c,s in rows:
        p,q=sorted((s-a+e)/(b-a) for e in (F(-3,10),F(3,10)))
        k=(a-c)/(b-a)
        lower.append((p,k))
        upper.append((q,k))
    lo,hi=F(0),F(1)
    for (p,k),(q,m) in product(lower,upper):
        if k>m:
            hi=min(hi,(q-p)/(k-m))
        elif k<m:
            lo=max(lo,(q-p)/(k-m))
        elif p>q:
            return None
    return float(lo),float(hi)


def load(name):
    return json.loads(gzip.decompress((o.EV/(name+".json.gz")).read_bytes()))


def rows(root,r):
    key=str(r)
    record=load("ring-grid-z-result")["meshes"][key]
    (a,p),(b,_)=[peaks(root,r,z,record) for z in (.5,0)]
    fine=(b[:,None]-a).ravel()
    base=load("ring-oblique30")[key]
    tilt=load("ring-tilt30")[key]
    o.check(base["controls"] and tilt["controls"],"rails")
    for j,g,i,k in product(range(2),p["group_indices"],range(2),range(2)):
        scale=1000*p["peaks_um"][1]/g
        def move(t):
            l,h=base["index"][t][j]
            return F(str((l-h)*scale))
        x=move(0),move(i+1),F(str(tilt["delta"][k][j]*scale))
        for n,centres in enumerate([[-5.6 if r==24 else 8.6],fine[-1:],[min(fine),max(fine)]]):
            for s in centres:
                yield n,(*x,F(str(s)))


if __name__=="__main__":
    for src,sha in [
        ("oblique","31cf8203740d35a089fb2316f89b4beb8edf42c247b2e30f5a26cb1c63ff66b2"),
        ("tilt","72fdba243d6f1a8970681d6593c935db4aec82b8f59af8dd1a09a526404e7df9")
    ]:
        o.check(o.digest(o.EV/f"ring-{src}30.json.gz")==sha,"guide")
    a,b=[list(rows(Path(sys.argv[1]),r)) for r in (24,28)]
    for n in range(3):
        print(n,*(interval(v for j,v in group if j==n) for group in (a,b,a+b)))
