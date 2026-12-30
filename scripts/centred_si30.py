"""Conditional test of nonincreasing spectral weight on either side."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import band_si30 as b

PIN = '6c66fde96caf1d92119d388536f5b075a430d6ad31b2db9685721c654a729acb'
PLAN = b.PLAN.with_name('centred-si30-protocol.json')


def bound(x,k,d,a,n):
    if n%2 or x.shape!=(5,) or not np.all(np.diff(x)==5):
        raise ValueError('Grid must resolve all linear knots')
    depth = 4000*np.pi*d
    offsets = np.linspace(0,10,n+1)
    wave = x[2]+np.stack((-offsets,offsets))
    r = b.EDGES
    ends = []
    for s,j in [(1,0),(-1,1)]:  # upper and lower transmission
        y = np.exp(-depth*(1-s*.05*(a!='A'))*np.interp(wave,x,k[j])/wave)
        pick = np.maximum if s>0 else np.minimum
        edge = pick(y[:,1:],y[:,:-1])[...,None]
        lo,hi = (r[:-1],r[1:]) if s>0 else (r[1:],r[:-1])
        trans = b.power(edge,lo*(1-s*.01*(a!='A')),s*(a=='C'))
        trans *= (1+s*.03*(a!='A'))*(1+(k.max()/3.5)**2*(s>0 and a=='C'))
        mean = trans.cumsum(axis=1)/np.arange(1,n+1)[:,None]
        z = b.inverse(pick.reduce(mean,axis=(0,1)),hi)
        ends.append(-pick.reduce(-z)*x[2]/depth-s*b.PAD)
    return np.array(ends)


def samples(x,k,d):
    w = np.linspace(x[0],x[-1],10001)
    q = w-x[2]
    t = b.power(np.exp(-4000*np.pi*d*np.array([np.interp(w,x,v) for v in k])/w),.33)
    # Independent finite quadrature. Equal weights with half endpoints.
    for f in (np.ones_like(q),10-abs(q),np.exp(-q*q/18)*(q>=0)):
        f[[0,-1]] *= .5
        yield b.inverse(t@f/f.sum(),.33)*x[2]/(4000*np.pi*d)


def run(root):
    plan = json.loads(b.src.checked(PLAN,PIN))
    b.src.checked(Path(b.__file__),plan['code'])
    b.src.checked(PLAN.with_name('band-si30.json.gz'),plan['prior'])
    prior = json.loads(b.src.checked(b.PLAN,b.PIN))
    tables,_,_ = b.src.inputs(root,json.loads(b.src.checked(b.src.PLAN,prior['tables'])))
    rows = []
    for nm,d in [b.CASES[i] for i in (6,8,9)]:
        t = float(tables['W'][nm][0])
        h = min(.0005,.15*t)
        w = np.arange(nm-10,nm+11,5)
        k,u,p = np.array([tables['J'][i] for i in w],float).T
        for delta in (0,p,u):
            both = np.stack([k-delta,k+delta])
            for a in 'ABC':
                coarse,fine = [bound(w,both,d,a,n) for n in (128,256)]
                change = (fine-coarse)*[1,-1]
                if min(change)<-b.PAD:
                    raise ArithmeticError(change)
                lo,hi = fine
                if a=='A' and any(min(y)<lo or max(y)>hi for y in samples(w,both,d)):
                    raise ArithmeticError('Profile escaped')
                gate = 'R' if t-h<=lo<=hi<=t+h else 'G' if lo<=t+h and hi>=t-h else 'X'
                rows.append([lo,hi,max(change),gate+('+' if lo<=t<=hi else '-')])
    return dict(plan=PIN,code=b.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows)


if __name__=='__main__':
    data = run(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('xb') as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))
    for i in range(0,27,3):
        print(i,*data['rows'][i:i+3])
