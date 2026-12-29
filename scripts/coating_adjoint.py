"""Normal-incidence power adjoint with independent field-matching and process controls."""
import argparse
import gzip
from hashlib import sha256
import itertools
import json
from pathlib import Path

import numpy as np

PLAN = Path("docs/verification/coating-adjoint-protocol.json")


def stack(index,d,w):
    index,d,w = (np.asarray(x,float) for x in (index,d,w))
    if (any(a.ndim!=1 or not a.size or not np.all(np.isfinite(a)) or a.min()<=0 for a in (index,d,w))
            or len(index)!=len(d)+2):
        raise ValueError("Use positive finite indices, thicknesses and vacuum wavelengths")
    return index,d,w


def adjoint(index,d,w):
    """Return powers and the thickness gradient of their mean, per micrometre."""
    n,d,w = stack(index,d,w)
    f = (n[:-1]-n[1:])/(n[:-1]+n[1:])
    r = f[-1]
    trace = []
    for j in reversed(range(len(d))):
        k = 4j*np.pi*n[j+1]/w
        p = np.exp(k*d[j])
        q = r*p
        den = 1+f[j]*q
        trace.append((k*q,p,(1-f[j]**2)/den**2))
        r = (f[j]+q)/den
    # dJ = Re(sum(lambda * dr)), with the conjugation already in lambda.
    weight = 2*r.conj()/len(w)
    grad = []
    for local,prop,derivative in reversed(trace):
        weight *= derivative
        grad.append(np.real(weight@local))
        weight *= prop
    return abs(r)**2,np.array(grad)


def continuity(index,d,w):
    """Solve for outgoing and internal waves by tangential E/H continuity."""
    n,d,w = stack(index,d,w)
    dim = 2*len(n)-2
    a = np.zeros((len(w),dim,dim+2),complex)
    for j in range(len(n)-1):
        phase = np.exp(2j*np.pi*n[j]*(d[j-1] if j else 0)/w)
        a[:,2*j:2*j+2,2*j:2*j+4] = np.array([
            [1,1,-1,-1],[n[j],-n[j],-n[j+1],n[j+1]]])
        a[:,2*j:2*j+2,2*j] *= phase[:,None]
        a[:,2*j:2*j+2,2*j+1] /= phase[:,None]
    result = np.linalg.solve(a[:,:,1:-1],-a[:,:,:1])[:,:,0]
    return abs(result[:,0])**2,abs(result[:,-1])**2*n[-1]/n[0]


def optimise(index,d,w,bounds):
    x = np.asarray(d,float)
    history = []
    for _ in range(200):
        powers,g = adjoint(index,x,w)
        value = powers.mean()
        scale = .1
        while scale>1e-14:
            trial = np.clip(x-scale*g,*bounds)
            if np.linalg.norm(trial-x)<1e-12:
                return x,history
            score = adjoint(index,trial,w)[0].mean()
            if score<=value+1e-4*g@(trial-x):
                history.append(float(score))
                x = trial
                break
            scale /= 2
        else:
            raise ValueError("No descent step")
    return x,history


def audit(n,x,w):
    r,g = adjoint(n,x,w)
    R,T = continuity(n,x,w)
    def check(h):
        derivative = [(continuity(n,x+v,w)[0].mean()-continuity(n,x-v,w)[0].mean())/(2*h)
                      for v in np.eye(len(x))*h]
        return np.array(derivative)-g
    return [float(np.max(abs(v))) for v in (r-R,R+T-1,check(1e-5),check(2.5e-6))]


def spread(n,x,w,bounds,noise):
    a = np.array([continuity(n,z,w)[0].max() for z in noise+x])
    valid = ((noise+x>=bounds[0])&(noise+x<=bounds[1])).all(1)
    accepted = valid & (a<=.02)
    p = accepted.mean()
    u = 1.959963984540054**2/len(a)
    interval = (p+u/2+np.array([-1,1])*np.sqrt(u*p*(1-p)+u*u/4))/(1+u)
    return dict(count=int(accepted.sum()),draws=len(a),wilson95=interval.tolist(),
                outside=int((~valid).sum()),median_max_R=float(np.median(a)))


def evaluate():
    from backend.thin_film import _sample
    p = json.loads(PLAN.read_bytes())
    n = np.array(p["indices"])
    w = np.array(p["training"])
    bounds = p["bounds"]
    start = np.array(p["start"])
    quarter = 1.55/(4*n[1:-1])
    grid = min(itertools.product(np.linspace(*bounds,13),repeat=3),
               key=lambda x:continuity(n,x,w)[0].mean())
    answer,history = optimise(n,start,w,bounds)
    designs = dict(start=start,quarter=quarter,grid=np.array(grid),adjoint=answer)
    points = [*designs.values(),*np.random.default_rng(536).uniform(.07,.31,(8,3))]
    checks = np.array([audit(n,x,w) for x in points])
    single = np.array([_sample(float(lam),n[1],0.,start[0],n[0],n[-1])["R"] for lam in w])
    diff = max(abs(single-adjoint(n[[0,1,-1]],start[:1],w)[0]))
    validated = (diff<=1e-11 and np.all(checks<=[1e-11,1e-11,2e-6,2e-7]))
    all_w = np.sort(np.r_[w,p["holdout"]])
    draws = np.random.Generator(np.random.PCG64(8123)).standard_normal((1024,4))
    cases = {}
    for key,x in designs.items():
        a,b = [continuity(n,x,band)[0] for band in (w,p["holdout"])]
        cases[key] = dict(d_um=x.tolist(),train=a.tolist(),test=b.tolist(),mean=[float(a.mean()),float(b.mean())],
            shared=spread(n,x,all_w,bounds,.003*draws[:,:1]+.002*draws[:,1:]),
            independent=spread(n,x,all_w,bounds,np.hypot(.003,.002)*draws[:,1:]))
    result = np.array(cases["adjoint"]["mean"])
    passed = validated and np.all(result<.01) and all(np.all(result<=c["mean"]) for c in cases.values())
    return dict(protocol=sha256(PLAN.read_bytes()).hexdigest(),script=sha256(Path(__file__).read_bytes()).hexdigest(),
                cases=cases,validated=bool(validated),design_passed=bool(passed),iterations=len(history),
                projected_gradient_inf=float(np.max(abs(np.clip(answer-adjoint(n,answer,w)[1],*bounds)-answer))),
                check_order="start quarter grid adjoint 8 random, per row R mismatch, energy error, gradient errors coarse and fine",
                checks=checks.tolist(),film_error=float(diff),numpy=np.__version__)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    report = evaluate()
    with parser.parse_args().output.open("xb") as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    for k,v in report["cases"].items():
        print(k,v["mean"],v["shared"]["count"],v["independent"]["count"])
    print(report["validated"],report["design_passed"],report["iterations"],np.max(report["checks"],axis=0))
