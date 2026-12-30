"""Grade both passive models on identical near-IR vacuum wavelengths."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from backend.thin_film import _sample
from scripts import franta_si30 as run
from scripts.franta_si30 import require,W


def load(base):
    tables = []
    for label,blob in zip(("20C","25C","300K"),json.loads(run.PLAN.read_bytes())["blobs"],strict=True):
        raw = (base/f"Franta-{label}.yml").read_bytes()
        require(hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==blob)
        body = raw.decode().split("data: |")[1]
        x,n,k = np.loadtxt(body.splitlines()).T
        use = (.72<x)&(x<1)
        x,y = x[use], (n+1j*k)[use]
        require(np.all(np.diff(x)>0) and x[0]<.74 and x[-1]>.96 and np.isfinite(y).all()
                and y.real.min()>1 and y.imag.min()>.0001)
        if tables:
            np.testing.assert_array_equal(x,grid)
        grid = x
        tables.append(y)
    tables.append(tables[0]+.37*(tables[1]-tables[0]))
    return grid,tables


def film(index):
    result = []
    for w,q in zip(W,index,strict=True):
        h = .35
        p = np.exp(2j*np.pi*q*h/w)
        r,_,_,t = np.linalg.solve([[1,-1,-p,0],[-1,-q,q*p,0],[0,p,1,-1],[0,q*p,-q,-1]],
                                   [-1,-1,0,0])
        app = _sample(w,q.real,q.imag,h,1,1)
        np.testing.assert_allclose([r,t],[complex(*app[k]) for k in "rt"],atol=1e-12,rtol=0)
        result.append([r,t])
    return np.array(result).T


def metrics(a,b):
    require(a.shape==b.shape and np.isfinite([a,b]).all())
    delta = abs(a-b)
    if a.ndim==1:
        require(a.size and a.real.min()>0 and b.real.min()>0 and
                a.imag.min()>=0 and b.imag.min()>.0001)
        return np.array([abs(a.real-b.real),abs(a.imag-b.imag),abs(a.imag-b.imag)/b.imag]),[.01,.0005,.15]
    require(a.shape==(2,len(W)))
    power = abs(a)**2-abs(b)**2
    mask = (abs(a)**2>.01)&(abs(b)**2>.01)
    require(mask.any(axis=0).all())
    phase = abs(np.angle(a*b.conj()))*mask
    return np.array([abs(power).max(0),delta.max(0),abs(power.sum(0)),phase.max(0)]),[.025,.04,.012,.06]


def grade(a,b):
    values,limits = metrics(a,b)
    bits = 1<<np.arange(len(limits))
    failures = bits@(values>np.array(limits)[:,None])
    return ["".join(format(f,"x") for f in failures),
            *[float(f"{v:.7g}") for v in values.max(axis=1)]]


def score(base):
    frozen,seal = run.prepare(base)
    require(run.digest(run.FROZEN)=="1ff3282625a5364471f340cda9c780ae3b1fcedc4cded61c6bcd4b4bf8f7a239"
            and json.loads(run.FROZEN.read_bytes())==seal)
    x,tables = load(base)
    values = np.array([np.interp([.81,.83],x,y) for y in tables[:3]])
    ordered = np.diff(values,axis=0)
    rows = {}
    for key,(w,nk,source,z,native) in frozen.items():
        require(x[0]<min(w.min(),W.min()) and x[-1]>max(w.max(),W.max()))
        analytic = film(z)
        rows[key] = [grade(a,analytic) for a in native]+[grade(*native)]
        for i,y in enumerate(tables):
            def compare(f):
                b = f(w)
                target = f(W)
                ref = film(target)
                n = film(z.real+1j*target.imag)
                k = film(target.real+1j*z.imag)
                return [grade(nk,b),grade(source,b),*(grade(t,ref) for t in (analytic,n,k,*native))]
            primary = compare(lambda u:np.interp(u,x,y))
            alt = compare(lambda u:np.interp(1/u,1/x[::-1],y[::-1]))
            rows[key+str(i)] = [primary,[r[0] for r in alt]]
    return dict(script=run.digest(Path(__file__)),freeze=run.digest(run.FROZEN),
                rising=[bool((p>0).all()) for p in (ordered.real,ordered.imag)],rows=rows)


if __name__=="__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("output",type=Path)
    args.add_argument("--root",type=Path,default=run.ROOT)
    a = args.parse_args()
    result = score(a.root)
    with a.output.open("xb") as out:
        out.write(gzip.compress(json.dumps(result,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    print(json.dumps(result))
