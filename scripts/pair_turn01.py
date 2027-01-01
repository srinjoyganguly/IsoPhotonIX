"""Predict 35-block trains using only the first 8, 12 or 16 blocks."""
import cmath
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts.tail01 import PRIOR, axis, check, digest

PLAN = "f2bdb6f09c124905c074be9dbdf4e88e3a30800cc1a3e4825156702945376da8"
TAIL = "910ba73f37a2ace9c6bee459905259dbd0e8e4ada068d74240bef6c7c4d4af82"


def explicit(z, order, n):
    # Normal equations assembled term by term, independent of the SVD fit.
    x = z[order-1:-1]
    y = z[order:]
    def inner(u,v):
        return sum(s.conjugate()*t for s,t in zip(u,v,strict=True))
    xx, xy = inner(x,x), inner(x,y)
    if order==1:
        return [z[-1]*(xy/xx)**k for k in range(1,n+1)]
    w = z[:-2]
    ww,xw,wy = inner(w,w),inner(x,w),inner(w,y)
    det = xx*ww-xw*xw.conjugate()
    a = (xy*ww-xw*wy)/det
    b = (xx*wy-xw.conjugate()*xy)/det
    disc = cmath.sqrt(a*a+4*b)
    r,s = (a+disc)/2,(a-disc)/2
    if r==s:
        return [(z[-2]+k*(z[-1]/r-z[-2]))*r**k for k in range(2,n+2)]
    c = (z[-1]-s*z[-2])/(r-s)
    return [c*r**k+(z[-2]-c)*s**k for k in range(2,n+2)]


def predict(z, order, n):
    z = np.asarray(z,dtype=complex)
    x = np.lib.stride_tricks.sliding_window_view(z,order+1)
    a,_,_,sv = np.linalg.lstsq(x[:,:-1][:,::-1],x[:,-1],rcond=None)
    conditioning = float(sv[-1]/sv[0]) if sv[0] else 0.
    radii = abs(np.roots(np.r_[1.,-a]))
    past = z.tolist()
    for _ in range(n):
        past.append(a@past[-order:][::-1])
    forecast = np.array(past[-n:])
    valid = conditioning>=1e-6 and min(radii)>0 and max(radii)<1
    difference = None
    if valid:
        independent = explicit(z.tolist(),order,n)
        difference = float(np.max(abs(forecast-independent)))
        valid = difference<=1e-8
    return forecast,[conditioning,float(min(radii)),float(max(radii)),difference,bool(valid)]


def assess(row,trials,order,start):
    for j,(eligible,measured) in enumerate(zip(row["eligible"],row["full"],strict=True)):
        full = complex(*measured)
        for shift in trials:
            values = [complex(*v) for v in shift[j]]
            prompt,*z,remainder = values
            check(len(z)==35 and abs(sum(values)-full)<=1e-10, "drop sum")
            pred,stats = predict(z[:start],order,35-start)
            y = prompt+sum(z[:start])+sum(pred)
            err = float(max(abs(pred-z[start:])))
            power = float(abs(y)**2-abs(full)**2)
            phase = cmath.phase(y/full)
            passed = [stats[-1],err<=.005 and abs(remainder)<=.005,abs(power)<=.02,
                      bool(abs(phase)<=.10 and min(abs(y),abs(full))>=.02)]
            yield [eligible,stats,err,power,phase,passed]


def results(orders, intervals):
    def read(name,expected):
        path=axis.EV/name
        check(digest(path)==expected,"prior")
        return json.loads(gzip.decompress(path.read_bytes()))
    prior=read("turn01.json.gz",PRIOR)["raw"]
    parts=read("tail01.json.gz",TAIL)["blocks"]
    out={}
    for order in orders:
        for start in intervals:
            cases={key:list(assess(row,parts[key],order,start)) for key,row in prior.items()}
            a=np.array([r[-1] for group in cases.values() for r in group if r[0]],dtype=bool)
            score=[len(a),*a.sum(0).tolist(),int(a.all(1).sum())]
            print(order,start,score)
            out[f"{order}-{start}"]=dict(cases=cases,score=score)
    return out


if __name__=="__main__":
    check(digest(axis.EV/"pair-turn01.md")==PLAN,"plan")
    report=dict(code=digest(__file__),plan=PLAN,prior=PRIOR,tail=TAIL,results=results((1,2),(8,12,16)))
    with Path(sys.argv[1]).open("xb") as f:
        data=json.dumps(report,allow_nan=False,separators=(",",":")).encode()
        f.write(gzip.compress(data,mtime=0))
