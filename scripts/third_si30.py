"""Joint synthetic yield via conditional third-layer pass intervals. Lengths in µm."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

from scripts import score_shape_si30 as old

m,s = old.m,old.s
PLAN = s.PLAN.with_name('third-si30-protocol.json')
PIN = '7cf4f5ae0622cdbe0cfe2b6f7673f2e28a49567639b7f8d5dafc3671d9803427'
W = np.array(m.inputs()[1])
CHANNELS = [*s.CHANNELS,(22.5,False),(22.5,True)]


def controls():
    path = PLAN.with_name('shape-si30-design.json.gz')
    if (m.sha(PLAN)!=PIN or m.sha(PLAN.with_name('class-si30-validation.json.gz'))!=
            json.loads(PLAN.read_bytes())['parent'] or m.sha(path)!=old.PIN):
        raise ValueError('Registration mismatch')
    d = json.loads(gzip.decompress(path.read_bytes()))
    if d['script']!=m.sha(s.__file__) or d['protocol']!=m.sha(s.PLAN):
        raise ValueError('Different controls')
    return [np.array(d['best'][str(d['selected'][str(k)])]['x']) for k in [2,3]]


def harmonic(n,x,y):
    # R <= .02 iff c + 2 Re(P exp(i k d3)) <= 0.
    a,p = np.array(CHANNELS).T
    u = np.sqrt(n[:,None]**2-np.sin(np.radians(a))**2)
    h = np.where(p,n[:,None]**2/u,u)
    r = ((h[:-1]-h[1:])/(h[:-1]+h[1:]))[:,:,None,None,None]
    k = (4*np.pi*u[:,:,None]/W)[...,None,None]
    A,B,C,D = r[2],r[3],1,r[2]*r[3]
    for i,d in [(1,y),(0,x)]:
        e = np.exp(1j*k[i+1]*d)
        A,B,C,D = r[i]*C+e*A,r[i]*D+e*B,C+r[i]*e*A,D+r[i]*e*B
    c = abs(A)**2+abs(B)**2-.02*(abs(C)**2+abs(D)**2)
    P = A.conj()*B-.02*C.conj()*D
    return c,P,k[3]


def window(model,mu):
    c,P,k = model
    radius = 2*abs(P)
    angle = np.arccos(np.clip(c/np.maximum(radius,1.e-300),-1,1))
    width = np.where(c<=-radius,np.inf,angle/k)
    centre = -np.angle(-P)
    centre = (centre+2*np.pi*np.rint((k*mu-centre)/(2*np.pi)))/k
    return (centre-width).max((0,1)),(centre+width).min((0,1))


@lru_cache(None)
def rule(nodes):
    return np.polynomial.legendre.leggauss(nodes)


def predict(x,nodes):
    from scipy.special import ndtr
    n,d = s.split(x)
    def grid(t):
        a,b = max(-6,(.06-t)/m.NOISE),min(6,(.32-t)/m.NOISE)
        z,w = rule(nodes)
        return (b-a)/2*z+(a+b)/2,(b-a)/2*w
    u,wu = grid(d[0])
    v,wv = grid(d[1])
    u = u[:,None]
    x,y = d[0]+m.NOISE*u,d[1]+m.NOISE*v
    model = harmonic(n,x,y)
    def integrate(r):
        a = 1-r*r
        density = np.exp(-.5*(u*u-2*r*u*v+v*v)/a)/(2*np.pi*np.sqrt(a))
        mu = d[2]+m.NOISE*r/(1+r)*(u+v)
        std = m.NOISE*np.sqrt(1-2*r*r/(1+r))
        lo,hi = window(model,mu)
        lo = np.maximum(.06,lo)
        hi = np.minimum(np.minimum(.32,m.CAP-x-y),hi)
        mass = ndtr((hi-mu)/std)-ndtr((lo-mu)/std)
        return wu@(density*np.maximum(mass,0))@wv
    return np.array([integrate(9/13),integrate(0)])


def fit(x):
    from scipy.optimize import minimize
    order = np.argsort(x[:3])
    scale = np.array([1,1,1,10,10,10,1])
    def residual(z):
        v = z/scale
        c = s.constraints(v,W,np.zeros((1,3)),order)[0]
        return np.r_[c,predict(v,20)-v[-1]]
    bounds = [(1.1,3.4)]*3+[(10*m.LOW,10*(.32-3.5*m.NOISE))]*3+[(0,1)]
    start = np.r_[x[:6],min(predict(x,20))]
    ans = minimize(lambda z:-z[-1],start*scale,method='SLSQP',bounds=bounds,
                   constraints=dict(type='ineq',fun=lambda z:residual(z)-1e-10),
                   options=dict(maxiter=150,ftol=1e-10))
    v = ans.x/scale
    v[-1] = 1.  # Fixed unit radius for independent derivative checks.
    score = float(min(residual(ans.x)))
    n,d = s.split(v)
    margin = min(min(d)-m.LOW,.32-3.5*m.NOISE-max(d),m.TOTAL-sum(d))
    ok = (ans.success and score>=-1e-9 and margin>=-1e-12 and
          min(np.diff(n[1:-1][order]))>=.001 and min(n[1:-1])>=1.1 and max(n[1:-1])<=3.4)
    return dict(x=v.tolist(),iterations=ans.nit,status=int(ans.status),residual=score,
                eligible=bool(ok),forecast=[predict(v,t).tolist() for t in (20,48)])


def trial(arg):
    folder,index,seed,tag = arg
    path = folder/f'{index}.json'
    key = dict(seed=seed.tolist(),**tag)
    if path.exists():
        row = json.loads(path.read_bytes())
        if row['key']!=key:
            raise ValueError('Stale checkpoint')
        return row['result']
    if index<192:
        result = s.fit(seed,np.argsort(seed[:3]),W)
        if result['eligible']:
            result['prediction'] = float(min(predict(np.array(result['x']),20)))
    else:
        result = fit(seed)
    temp = path.with_suffix('.part')
    temp.write_text(json.dumps(dict(key=key,result=result),allow_nan=False))
    temp.rename(path)
    print(index,result['status'],result['eligible'],result['iterations'],flush=True)
    return result


def starts():
    rng = np.random.Generator(np.random.PCG64(95081))
    for order in permutations(range(3)):
        for i in range(32):
            n = np.empty(3)
            n[list(order)] = np.sort(rng.uniform(1.1,3.4,3))
            yield np.r_[n,m.LOW+m.SLACK*rng.dirichlet(np.ones(4))[:3]]


def design(folder):
    import scipy
    prior = controls()[1]
    folder.mkdir(exist_ok=True)
    tag = dict(protocol=PIN,source=m.sha(__file__),numpy=np.__version__,scipy=scipy.__version__)
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(trial,[(folder,i,x,tag) for i,x in enumerate(starts())]))
        ids = []
        for lo in range(0,192,32):
            group = [j for j in range(lo,lo+32) if rows[j]['eligible']]
            ids.extend(sorted(group,key=lambda j:-rows[j]['prediction'])[:8])
        seeds = [np.array(rows[i]['x']) for i in ids]+[prior]
        final = list(pool.map(trial,[(folder,i+192,x,tag) for i,x in enumerate(seeds)]))
    ok = [j for j,r in enumerate(final) if r['eligible']]
    winner = max(ok,key=lambda j:min(final[j]['forecast'][-1])) if ok else None
    all_rows = json.dumps(rows+final,allow_nan=False,separators=(',',':')).encode()
    return dict(**tag,sha256=sha256(all_rows).hexdigest(),seeds=ids+[None],
                outcomes=[[r['status'],r['iterations'],r['eligible']] for r in rows+final],
                chosen=winner,selection=final[winner] if ok else None)


if __name__=='__main__':
    m.save(Path(sys.argv[2]),design(Path(sys.argv[1])))
