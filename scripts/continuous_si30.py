"""Synthetic coating with simultaneous index and thickness sensitivities."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import score_order_si30 as old

m = old.m
PLAN = m.PLAN.with_name("continuous-si30-protocol.json")
CHANNELS = [(0,False),(45,False),(45,True)]
NOISE = old.o.stresses()


def controls():
    if (m.sha(PLAN)!="fc2936f236fea54a0fa8f65ab32c6ff5acaedb0ea1f9aed355a97a9e2f49582f"
            or m.sha(PLAN.with_name("order-si30-validation.json.gz"))!=json.loads(PLAN.read_bytes())["parent"]):
        raise ValueError("Unexpected registration")
    return [np.r_[row["index"][1:-1],row["d"]] for row in old.read()[:2]]


def response(x,w,deg,tm):
    # Tangential E field, three lossless layers. Columns n1..n3, then d1..d3.
    n = np.r_[1.,x[:3],3.48]
    d = x[3:6]+NOISE
    u = np.sqrt(n*n-np.sin(np.radians(deg))**2)
    y = n*n/u if tm else u
    dy = (2*n/u-n**3/u**3 if tm else n/u)[:,None]*np.eye(6)[[5,0,1,2,5]]
    dy[[0,-1]] = 0
    f = (y[:-1]-y[1:])/(y[:-1]+y[1:])
    df = 2*(dy[:-1]*y[1:,None]-dy[1:]*y[:-1,None])/(y[:-1]+y[1:])[:,None]**2
    r,g = f[-1],df[-1]
    for i in (2,1,0):
        phase = 4j*np.pi*u[i+1]*d[:,i,None]/w
        p = np.exp(phase)
        a = r*p
        da = p[...,None]*g
        da[...,i] += a*phase*n[i+1]/u[i+1]**2
        da[...,i+3] += a*phase/d[:,i,None]
        z = 1+f[i]*a
        r = (f[i]+a)/z
        g = ((1-a[...,None]**2)*df[i]+(1-f[i]**2)*da)/z[...,None]**2
    return abs(r)**2,2*np.real(g*r.conj()[...,None])


def constraints(x,w):
    powers,grad = map(np.array,zip(*(response(x,w,*k) for k in CHANNELS)))
    normal = powers[0,0].mean()
    oblique = powers[1:,0].mean()
    values = np.r_[x[0]-x[1]-.001,x[2]-x[0]-.001,m.TOTAL-sum(x[3:6]),
                   .9975-np.array([normal,oblique])/m.LIMITS,x[-1]-powers.ravel()/.02]
    e = np.eye(6)
    jac = np.vstack([e[0]-e[1],e[2]-e[0],-e[3:].sum(0),
                     -grad[0,0].mean(0)/.002,-grad[1:,0].mean((0,1))/.01,-grad.reshape(-1,6)/.02])
    return values,np.c_[jac,np.r_[np.zeros(5),np.ones(powers.size)]]


def optimise(start,w):
    from scipy.optimize import minimize

    initial = np.r_[start,0.]
    initial[-1] = max(-constraints(initial,w)[0][5:])+.01
    result = minimize(lambda x:x[-1],initial,jac=lambda x:np.eye(7)[-1],method="SLSQP",
        bounds=[(1.1,3.4)]*3+[(m.LOW,.32-3.5*m.NOISE)]*3+[(0,51)],
        constraints=dict(type="ineq",fun=lambda x:constraints(x,w)[0],jac=lambda x:constraints(x,w)[1]),
        options=dict(maxiter=250,ftol=1e-11))
    x = result.x
    margin = float(min(constraints(x,w)[0]))
    return dict(x=x.tolist(),status=int(result.status),updates=int(result.nit),margin=margin,
                eligible=bool(result.success and margin>=-1e-9 and sum(x[3:6])<=m.TOTAL+1e-12))


def freeze(path):
    import scipy

    w = m.inputs()[1]
    starts = controls()
    rng = np.random.Generator(np.random.PCG64(421313))
    for i in range(12):
        n = np.sort(rng.uniform(1.1,3.4,3))[[1,0,2]]
        starts.append(np.r_[n,m.LOW+m.SLACK*rng.dirichlet(np.ones(4))[:3]])
    all_rows = [optimise(x,w) for x in starts]
    eligible = [i for i,r in enumerate(all_rows) if r["eligible"]]
    index = min(eligible,key=lambda i:all_rows[i]["x"][-1]) if eligible else None
    blob = json.dumps(all_rows,allow_nan=False,separators=(",",":")).encode()
    with path.open("xb") as out:
        out.write(blob)
    return dict(protocol=m.sha(PLAN),script=m.sha(__file__),numpy=np.__version__,scipy=scipy.__version__,
                trials=sha256(blob).hexdigest(),chosen=index,solution=all_rows[index] if eligible else None,
                outcomes=[[r["status"],r["eligible"],r["x"][-1]] for r in all_rows])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("trials",type=Path)
    a = p.parse_args()
    m.save(a.output,freeze(a.trials))
