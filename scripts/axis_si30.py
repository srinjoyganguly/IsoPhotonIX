"""Check first and last conditional thicknesses against direct joint sampling."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from scripts import score_third_si30 as prior

f,m = prior.fit,prior.m
PLAN = f.PLAN.with_name('axis-si30-protocol.json')
PIN = 'a99097beeb81e72c11aa86775c3c125714c737940bda8dce524066f503200462'


def inputs():
    p = f.PLAN.with_name('third-si30-validation.json.gz')
    if (m.sha(PLAN)!=PIN or m.sha(p)!=json.loads(PLAN.read_bytes())['parent'] or
        m.sha(prior.__file__)!='e254a008c238937d83e77ad8bac304dacc2fda32d61af974cb1eeaf923aa2d04'):
        raise ValueError('Unregistered comparator')
    return f.controls()[1],prior.selected()


def integral(x,count,first=True):
    from scipy.special import ndtr
    n,d = f.s.split(x)
    if first:
        n,d = n[::-1],d[::-1]
    a,b = np.maximum(.06,d-6*m.NOISE),np.minimum(.32,d+6*m.NOISE)
    def grid(i):
        z,w = f.rule(count)
        return ((a[i]+b[i])/2+z*(b[i]-a[i])/2,w*(b[i]-a[i])/(2*m.NOISE))
    u,h = grid(0)
    v,j = grid(1)
    u = u[:,None]
    cap = np.minimum(b[2],m.CAP-u-v)
    c,p,k = f.harmonic(n,u,v)
    radius = 2*abs(p)
    half = np.arccos(np.clip(c/np.maximum(radius,1e-300),-1,1))/k
    active = (c>-radius)&(c<radius)
    half[c<=-radius] = np.inf
    period = 2*np.pi/k
    phase = -np.angle(-p)/k
    u,v = (u-d[0])/m.NOISE,(v-d[1])/m.NOISE
    result = []
    for r in (9/13,0):
        mu = d[2]+m.NOISE*r*(u+v)/(1+r)
        sd = m.NOISE*np.sqrt(1-2*r*r/(1+r))
        centre = phase+period*np.rint((mu-phase)/period)
        lo,hi = centre-half,centre+half
        other = (active&((lo+period<cap)|(hi-period>a[2]))).any((0,1))&(cap>a[2])
        left,right = np.maximum(a[2],lo.max((0,1))),np.minimum(cap,hi.min((0,1)))
        q = ndtr((right-mu)/sd)-ndtr((left-mu)/sd)
        z = np.exp(-(u*u-2*r*u*v+v*v)/(2*(1-r*r)))/(2*np.pi*np.sqrt(1-r*r))
        result.append([h@(z*q.clip(0))@j,h@(z*other)@j])
    return np.array(result).T


def net(i):
    from scipy.special import ndtri
    from scipy.stats import qmc
    z = ndtri(qmc.Sobol(4,scramble=True,seed=i).random_base2(16))
    if not np.isfinite(z).all():
        raise ArithmeticError('Infinite draw')
    rows = []
    for x in inputs():
        n,d = f.s.split(x)
        for err in (3*z[:,:1]+2*z[:,1:],np.sqrt(13)*z[:,1:]):
            t = d+err/1000
            ok = ((t>=.06)&(t<=.32)).all(1)&(t.sum(1)<=.35)
            for angle,tm in f.CHANNELS:
                R,T = m.matrix(n,t,f.W,angle,tm)
                if not abs(R+T-1).max()<=1e-11:
                    raise ArithmeticError('Invalid reference')
                ok &= (R<=.02).all(1)
            rows.append(int(ok.sum()))
    print(i,rows,flush=True)
    return rows


def converged(t):
    return abs(t[...,0,0,:]-t[...,1,0,:]).max()<=.0002 and t[...,1,1,:].max()<=1e-6


def check():
    import scipy
    t = np.array([[[integral(x,k,a) for k in [20,32,48,64,96,128]]
                   for a in (False,True)] for x in inputs()])
    with ProcessPoolExecutor(2) as pool:
        counts = list(pool.map(net,range(86312,86328)))
    ref = np.mean(counts,axis=0).reshape(2,2)/65536
    high = t[:,1,-1,0,:]
    valid = (converged(t[:,1,[3,5]]) and abs(high-ref).max()<=.0007 and
             np.diff(ref[:,0]).item()*np.diff(high[:,0]).item()>0)
    return dict(plan=PIN,source=m.sha(__file__),numpy=np.__version__,scipy=scipy.__version__,
                scores=t.round(10).tolist(),counts=counts,passed=bool(valid))


if __name__=='__main__':
    m.save(Path(sys.argv[1]),check())
