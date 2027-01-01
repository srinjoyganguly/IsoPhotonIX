"""Finite-aperture reciprocity identity on the bar channel."""
from pathlib import Path
import sys
import numpy as np

from scripts import review_half_circuit01 as d

h,b,c = d.h,d.b,d.c
PLAN = b.PLAN.with_name("circuit01-lorentz.txt")
PIN = "b6ff9258491b04814b3bf697af6be6df8c1b0a0447bf6d2027cfc734bf192706"
OUT = PLAN.with_suffix(".json.gz")


def field(raw,i):
    a = np.stack([raw[k+str(i)].reshape(-1,3) for k in "EH"])
    if a.dtype!=np.complex128 or not np.isfinite(a).all():
        raise ValueError("Invalid flux sample")
    return a


def reflected(u,v):
    # Reflection about x=0 reverses tangential axial-vector H. In unconjugated
    # Lorentz flux this cancels the subtraction sign in E1 x H2 - E2 x H1.
    if u.shape!=v.shape or u.ndim!=3 or u.shape[0]!=2:
        raise ValueError("Mismatched arrays")
    val = np.sum(u*v[::-1],axis=(0,1))/2
    def form(x):
        return np.einsum("ij,ij->j",x[0],x[1])
    np.testing.assert_allclose(val,(form(u+v)-form(u-v))/4,atol=1e-11,rtol=0)
    return val


def inputs(m):
    ref = b.sources(m)[1]
    with np.load(ref) as x:
        inc = field(x,3 if m>=24 else "")
    cols = {}
    hashes = []
    for case in ("S","1","3"):
        _,row = d.measured(m,case)
        hashes.append(row["data"])
        with np.load(h.ROOT/f"{m}-{case}/fields.npz") as f:
            cols[case] = [field(f,i) for i in (4,5)]
    return inc,cols,[c.sha(ref),*hashes]


REV = "989fc6a9b4df6809f8c723c6da4acfb0ed65c4305794de071316e11287dfe81c"


def chunks(m):
    # Two tangential components each with an interior, absorber and mirror slab.
    return [(2,2*m+2,n) for n in (5*m//4-2,2,2)]*2


def permutation(m):
    begin = 0
    result = []
    for shape in chunks(m):
        stop = begin+np.prod(shape)
        result.append(np.arange(begin,stop).reshape(shape)[::-1].ravel())
        begin = stop
    ix = np.concatenate(result)
    np.testing.assert_array_equal(ix[ix],np.arange(len(ix)))
    return ix


def forecast(m):
    if c.sha(PLAN)!=PIN or c.sha(PLAN.with_name("circuit01-xflip.txt"))!=REV:
        raise ValueError("Protocol")
    inc,cols,hashes = inputs(m)
    p = d.r.mutual.flux(inc)
    if not np.all(p<0):
        raise ValueError("Direction")
    ix = permutation(m)
    if len(ix)!=inc.shape[1]:
        raise ValueError("Unexpected aperture")
    def branch(flip):
        def product(a,z):
            return reflected(a,z[:,ix] if flip else z)
        denom = product(inc,inc)
        ratio = abs(denom/p)
        def predict(a,z):
            return c.native.as_pairs(sum(product(u,v) for u,v in zip(cols[a],cols[z],strict=True))/denom)
        return dict(ratio=ratio.tolist(),valid=bool(min(ratio)>=.9),
                    straight=predict("S","S"),mixed=predict("1","3"))
    scalar = sum(d.r.mutual.project(u,inc)[0]*d.r.mutual.project(v,inc)[0]
                 for u,v in zip(cols["1"],cols["3"],strict=True))
    return dict(m=m,plan=PIN,reflected=REV,worker=c.sha(Path(__file__)),inputs=hashes,
                direction=p.tolist(),same=branch(False),mirror=branch(True),scalar=c.native.as_pairs(scalar))


def sealed(m,write=False):
    p = h.ROOT/f"lorentz{m}.json"
    expected = forecast(m)
    if write and not p.exists():
        c.native.atomic_json(p,expected)
        with p.with_suffix(".sha256").open("x") as g:
            g.write(c.sha(p))
    if c.sha(p)!=p.with_suffix(".sha256").read_text() or c.read(p)!=expected:
        raise ValueError("Changed forecast")
    return dict(expected,seal=c.sha(p))


if __name__=="__main__":
    m = int(sys.argv[1])
    x = sealed(m,True)
    print(x["seal"],x["same"]["ratio"],x["mirror"]["ratio"])
