"""Recover the last six enlarged lead cases by changing SuperLU ordering."""
from functools import partial
from importlib import import_module
import sys
from unittest.mock import patch

import numpy as np
from scripts import extent_weak01 as e
from scripts.extent_weak01 import g

PLAN = "e2d119c949382508f1a9cf71334a49167c441e56e9295e0052740a577674730d"


def agreement(a,b):
    return abs(np.vdot(a,b))/(np.linalg.norm(a)*np.linalg.norm(b))


NESTED = "71f4304be4ede7a22704bc4158842309319289b73bc880a681eaa584de0b79b9"


def dissection(n):
    """Return both components at each site, with each separator last."""
    def split(block):
        if block.shape[0]<block.shape[1]:
            block = block.swapaxes(0,1)
        if len(block)<=8:
            yield from block.ravel()
        else:
            k = len(block)//2
            yield from split(block[:k])
            yield from split(block[k+1:])
            yield from block[k].ravel()
    return np.fromiter(split(np.arange(2*n*n).reshape(2,n,n).transpose(1,2,0)),int)


class Reordered:
    def __init__(self,a):
        from scipy.sparse.linalg import splu
        self.p = dissection(int(np.sqrt(a.shape[0]//2)))
        inv = np.argsort(self.p)
        b = a[self.p,:][:,self.p].tocsc()
        if b.nnz!=a.nnz or (b[inv,:][:,inv]-a).nnz:
            raise ValueError("Matrix round trip")
        self.lu = splu(b,permc_spec="NATURAL")
        self.first = a

    def solve(self,v):
        x = np.empty_like(v)
        x[self.p] = self.lu.solve(v[self.p])
        if self.first is not None:
            error = np.linalg.norm(self.first@x-v)/np.linalg.norm(v)
            print("First linear residual",error,flush=True)
            if not error<=1e-6:
                raise ValueError("Sparse solve")
            self.first = None
        return x


def study(s,cmd,nested=False):
    from scripts import review_weaksolid30 as review
    m = s.m
    name,protocol = ("nested",NESTED) if nested else ("order",PLAN)
    path = m.DOC/f"{name}-weak01.json"
    spec = m.read(path)
    if (cmd not in ("500","review") or m.sha(path)!=protocol or m.sha(e.__file__)!=spec["worker"]
        or spec["parent"]!=e.PLAN):
        raise ValueError("Protocol")
    arpack = import_module("scipy.sparse.linalg._eigen.arpack.arpack")
    factor = Reordered if nested else partial(arpack.splu,permc_spec="MMD_AT_PLUS_A")
    folder = g.ROOT.parent/name
    if cmd=="500":
        folder.mkdir(exist_ok=True)
    original = g.case

    def ordered(s,r,w,L,slow,new):
        stem = folder/f"{r}-{w}-{L}-{int(slow)}.json"
        fresh = new and not stem.exists()
        count = 0

        def lu(a):
            nonlocal count
            count += 1
            return factor(a)

        with (patch.object(g,"ROOT",folder),patch.object(g,"PLAN",protocol),
              patch.object(arpack,"splu",lu)):
            v = original(s,r,w,L,slow,new)
        if count!=int(fresh):
            raise ValueError("Sparse factorisation")
        return v

    def dispatch(s,r,w,L,slow,new):
        if r==500 and (L==14 or (L==12 and slow)):
            return ordered(s,r,w,L,slow,new)
        return original(s,r,w,L,slow,new)

    table = []
    for w in s.W:
        other = folder.parent/"extent"
        with patch.object(g,"ROOT",other),patch.object(g,"PLAN",e.PLAN):
            a = original(s,500,w,12,False,False)
        b = ordered(s,500,w,12,False,cmd=="500")
        name = f"500-{w}-12-0.npz"
        with np.load(other/name) as x,np.load(folder/name) as y:
            np.testing.assert_array_equal(x["x"],y["x"])
            score = [agreement(x[k],y[k]) for k in ("E","H")]
        diff = b["n"]-a["n"]
        table.append(dict(id=b["id"],overlap=score,shift=diff))
        print(table[-1],flush=True)
        if not (a["ok"] and b["ok"] and min(score)>=1-1e-9 and abs(diff)<=1e-10):
            raise ValueError("Reordering check")
    write = review.archive

    def archive(record,out):
        record["order"] = dict(plan=protocol,worker=m.sha(__file__),pilots=table)
        write(record,out)

    with patch.object(g,"case",dispatch),patch.object(review,"archive",archive):
        e.study(s,cmd)


if __name__=="__main__":
    if sys.argv[1:-1] not in ([],["nested"]):
        raise ValueError("Ordering")
    with g.p.model.session() as (_,s,_,_):
        study(s,sys.argv[-1],sys.argv[1:-1]==["nested"])
