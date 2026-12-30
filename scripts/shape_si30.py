"""Search one-dimensional layer count, order, refractive indices and thicknesses."""
import argparse
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

from scripts import score_continuous_si30 as earlier

m = earlier.m
PLAN = earlier.c.PLAN.with_name('shape-si30-protocol.json')
PIN = '8208283a111d7d812c220b0f634e933c86f5debb6b7b0d2590542b0ccebe73e3'
CHANNELS = earlier.c.CHANNELS


def margin(layers):
    return m.CAP-3.5*np.hypot(.003*layers,.002*np.sqrt(layers))


def noise(layers):
    # Unit covariance ellipsoid samples under both process laws.
    eye = np.eye(layers)
    corners = np.array(list(product((-1,1),repeat=layers)))/np.sqrt(layers)
    u = np.vstack([eye,-eye,corners])
    shared = .002*eye+(np.sqrt(.002**2+layers*.003**2)-.002)/layers
    both = np.vstack([u*m.NOISE,u@shared])
    return np.vstack([np.zeros(layers),.5*both,both])


def split(x):
    l = len(x)//2
    return np.r_[1.,x[:l],3.48],x[l:2*l]


def response(x,w,stress,t,p):
    # Tangential reflection recursion and total sensitivities.
    n,d = split(x)
    layers = len(d)
    perturb = d+x[-1]*stress
    u = np.sqrt(n*n-np.sin(np.radians(t))**2)
    y = n*n/u if p else u
    dy = 2*n/u-n**3/u**3 if p else n/u
    j = np.zeros((layers+2,len(x)))
    np.fill_diagonal(j[1:-1],dy[1:-1])
    a = (y[:-1]-y[1:])/(y[:-1]+y[1:])
    b = 2*(j[:-1]*y[1:,None]-j[1:]*y[:-1,None])/(y[:-1]+y[1:])[:,None]**2
    r,g = a[-1],b[-1]
    for i in reversed(range(layers)):
        phase = (4j*np.pi*u[i+1]/w)*perturb[:,i,None]
        q = np.exp(phase)
        f = q*r
        h = q[...,None]*g
        h[...,i] += f*phase*n[i+1]/u[i+1]**2
        derivative = f*(4j*np.pi*u[i+1]/w)
        h[...,i+layers] += derivative
        h[...,-1] += derivative*stress[:,i,None]
        den = 1+a[i]*f
        r = (a[i]+f)/den
        g = ((1-f[...,None]**2)*b[i]+(1-a[i]**2)*h)/den[...,None]**2
    return abs(r)**2,2*np.real(r.conj()[...,None]*g)


def constraints(x,w,directions,order):
    l = len(order)
    r,g = map(np.array,zip(*(response(x,w,directions,*ch) for ch in CHANNELS)))
    v = np.concatenate([np.diff(x[order])-.001,[margin(l)-sum(x[l:-1])],
                        .9975-np.array([r[0,0].mean(),r[1:,0].mean()])/m.LIMITS,
                        1-r.ravel()/.02])
    eye = np.eye(len(x))
    jac = np.vstack([np.diff(eye[order],axis=0),-eye[l:-1].sum(0),
                     -g[0,0].mean(0)/.002,-g[1:,0].mean((0,1))/.01,-g.reshape(-1,len(x))/.02])
    return v,jac

def fit(start,order,w):
    from scipy.optimize import minimize

    size = len(order)
    stress = noise(size)
    cache = None
    def evaluate(x):
        nonlocal cache
        if cache is None or not np.array_equal(cache[0],x):
            cache = x.copy(),constraints(x,w,stress,order)
        return cache[1]
    result = minimize(lambda v:-v[-1],np.r_[start,1.],jac=lambda v:-np.eye(len(v))[-1],
        method='SLSQP',bounds=[(1.1,3.4)]*size+[(m.LOW,.32-3.5*m.NOISE)]*size+[(0,3.5)],
        constraints=dict(type='ineq',fun=lambda v:evaluate(v)[0],jac=lambda v:evaluate(v)[1]),
        options=dict(maxiter=250,ftol=1e-10))
    x = result.x
    residual = float(np.min(evaluate(x)[0]))
    d = split(x)[1]
    allowance = min(min(d)-m.LOW,.32-3.5*m.NOISE-max(d),margin(size)-sum(d))
    return dict(x=x.tolist(),status=int(result.status),iterations=int(result.nit),residual=residual,
                eligible=bool(result.success and residual>=-1e-9 and allowance>=-1e-12))


def starts(control):
    rng = np.random.Generator(np.random.PCG64(55072))
    for l in range(2,5):
        slack = margin(l)-l*m.LOW
        for perm in permutations(range(l)):
            order = np.array(perm)
            n = np.empty(l)
            n[order] = 3.48**((np.arange(l)+.5)/l)
            yield order,np.r_[n,m.LOW+slack*(1/n)/(1/n).sum()]
            n[order] = np.sort(rng.uniform(1.1,3.4,l))
            yield order,np.r_[n,m.LOW+slack*rng.dirichlet(np.ones(l+1))[:l]]
    yield np.argsort(control[:3]),control


def design(folder):
    import scipy

    if m.sha(PLAN)!=PIN or m.sha(PLAN.with_name('continuous-si30-validation.json.gz'))!=json.loads(PLAN.read_bytes())['parent']:
        raise ValueError('Registration mismatch')
    control = np.array(earlier.read()['solution']['x'][:6])
    w = np.array(m.inputs()[1])
    folder.mkdir(exist_ok=True)
    meta = dict(protocol=PIN,script=m.sha(__file__),parent=m.sha(earlier.__file__),
                numpy=np.__version__,scipy=scipy.__version__)
    tests = []
    for i,(p,z) in enumerate(starts(control)):
        path = folder/f'{i}.json'
        identity = dict(**meta,order=p.tolist(),start=z.tolist())
        if path.exists():
            data = json.loads(path.read_bytes())
            if data['identity']!=identity:
                raise ValueError('Changed search')
            row = data['outcome']
        else:
            row = fit(z,p,w)
            raw = json.dumps(dict(identity=identity,outcome=row),allow_nan=False).encode()
            temp = path.with_suffix('.partial')
            with temp.open('xb') as f:
                f.write(raw)
            temp.rename(path)
        print(i,len(p),row['status'],row['iterations'],row['eligible'],flush=True)
        tests.append(row)
    def choose(size):
        indices = [i for i,t in enumerate(tests) if t['eligible'] and (not size or len(t['x'])==2*size+1)]
        return max(indices,key=lambda i:tests[i]['x'][-1]) if indices else None
    selected = {str(l):choose(l) for l in (2,3,4)}
    raw = json.dumps(tests,allow_nan=False,separators=(',',':')).encode()
    from hashlib import sha256
    return dict(**meta,chosen=choose(None),selected=selected,digest=sha256(raw).hexdigest(),
                outcomes=[[t['status'],t['iterations'],t['eligible']] for t in tests],
                best={str(i):tests[i] for i in selected.values() if i is not None})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    m.save(args.output,design(args.trials))
