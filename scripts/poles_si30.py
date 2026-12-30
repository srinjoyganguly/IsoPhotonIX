"""Joint damped lines. Frequency in cycles/µm, signed energy rate in c/µm."""
import argparse
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from scripts import review_ring_decay as prior

PLAN = prior.OUT.with_name("poles-si30-protocol.json")
sha = prior.m.sha
SEED = np.array([.64,.67])


def basis(t,p):
    v = np.exp(t[:,None]*(2j*np.pi*p[:,0]-p[:,1]/2))
    return np.stack([v.real,v.imag],axis=2).reshape(len(t),-1)


def pencil(y,dt):
    # Time-delay windows stack all receivers along the row dimension.
    width = len(y)//4
    H = np.lib.stride_tricks.sliding_window_view(y,width,axis=0).reshape(len(y)-width+1,-1)
    u,sv,_ = np.linalg.svd(H,full_matrices=False)
    for k in (4,6,8):
        z = np.linalg.eigvals(np.linalg.lstsq(u[:-1,:k],u[1:,:k],rcond=None)[0])
        z = z[z.imag>0]
        p = np.c_[np.angle(z)/(2*np.pi),-2*np.log(abs(z))]/dt
        if len(p)<2 or sv[k-1]<1e-13*sv[0]:
            yield None
        else:
            i = min(permutations(range(len(p)),2),key=lambda j:sum(abs(p[list(j),0]-SEED)))
            yield p[sorted(i,key=lambda j:p[j,0])]


def nonlinear(t,y):
    from scipy.optimize import least_squares

    def residual(flat):
        a = basis(t,flat.reshape(2,2))
        return (a@np.linalg.lstsq(a,y,rcond=None)[0]-y).ravel()
    v = least_squares(residual,[.64,0,.67,0],max_nfev=200,xtol=1e-13,gtol=1e-13,ftol=1e-13)
    if not v.success:
        raise ArithmeticError(v.message)
    return v.x.reshape(2,2)[np.argsort(v.x[::2])]


def fit(t,y):
    norm = np.linalg.norm(y,axis=0)
    if np.any(norm==0) or not np.allclose(np.diff(t),t[1]-t[0],rtol=0,atol=1e-9):
        raise ValueError("Require non-dark channels at a common cadence")
    z = y/norm
    p,a,b = pencil(z,t[1]-t[0])
    if p is None:
        raise ArithmeticError("Unresolved two-line Hankel subspace")
    return p,nonlinear(t,z),a,b


def window(data,start):
    t = np.round(data[:,0]-start,10)
    train = (t>=0)&(t<=100)
    test = ((t>100)&(t<=120)) if start<60 else ((t>=-20)&(t<0))
    if train.sum()!=801 or test.sum()!=160:
        raise ValueError("Incomplete trajectory")
    y = data[:,1:4]
    u = t[train]
    x = u-u.mean()
    energy = -(x@np.log(data[train,4]))/(x@x)
    pairs = [fit(u,y[train][:,channels]) for channels in ((0,1,2),(1,2),(0,2),(0,1))]
    checks = []
    for poles in pairs[0][:2]:
        a = basis(t,poles)
        coeff = np.linalg.lstsq(a[train],y[train],rcond=None)[0]
        delta = a@coeff-y
        err = [np.linalg.norm(delta[i],axis=0)/np.linalg.norm(y[i],axis=0) for i in (train,test)]
        c = coeff[0]-1j*coeff[1]
        checks.append(dict(relative=np.array(err).tolist(),
                           parity=[abs(c[1]/c[0]-1),abs(c[2]/c[0])]))
    return dict(energy=energy,checks=checks,
                poles=[[None if p is None else p.tolist() for p in g] for g in pairs])


def spread(v):
    return np.ptp(v)/min(v) if min(v)>0 else None


def stage(data):
    rows = [window(data,s) for s in prior.TIMES]
    # window, receiver subset, method, pole, frequency/rate
    p = np.array([[q[:2] for q in r["poles"]] for r in rows])
    k = np.array([r["energy"] for r in rows])
    f,g = np.moveaxis(p[:,:,:,0],-1,0)
    err = np.array([[q["relative"] for q in r["checks"]] for r in rows])
    parity = np.array([[q["parity"] for q in r["checks"]] for r in rows])
    bounds = np.stack([p.min((0,1,2)),p.max((0,1,2))])
    more = [q[0] for row in rows for block in row["poles"] for q in block[2:] if q is not None]
    flags = dict(positive=np.all(g>0),band=np.max(abs(f-1/1.55))<=.03,
                 train=err[:,:,0].max()<=.05,test=err[:,:,1].max()<=.05,
                 agreement=np.all(abs(g[:,:,0]/g[:,:,1]-1)<=.05),
                 stable=np.ptp(f)<=.002*f.min() and np.ptp(g)<=.05*g.min(),
                 energy=min(k)>0 and np.all(abs(g/k[:,None,None]-1)<=.1))
    result = dict(limits=bounds.tolist(),energy=k.tolist(),parity_max=parity.max((0,1)).tolist(),
                  passed=all(flags.values()),fail=[key for key,value in flags.items() if not value],
                  errors=err.max((1,3)).tolist(),higher=len(more),
                  higher_limits=[np.min(more,0).tolist(),np.max(more,0).tolist()] if more else [])
    return result,p[:,:,:,0].reshape(-1,2,2),rows


def evaluate(tables):
    info,array,details = zip(*(stage(a) for a in tables))
    counts = prior.matched(np.array(array).reshape(2,2,-1,2,2))
    need = array[0].shape[0]*4
    passed = all(d["passed"] for d in info) and list(counts.values())==[need]*4+[need//2]
    return dict(order="Coarse then fine, isolated then loaded. Limits min/max by pole and f,kappa. "
                     "Full-channel max train,test errors by window. Parity S/N minus one and E/N magnitudes. "
                     "Higher ranks eligible count of 24 and primary limits.",
                stages=info,counts=counts,need=need,passed=passed),details


def inputs():
    if (sha(PLAN)!="ee4f34a7df88a7abfa43741eb4970e97895da1f6c31cfdbc88d95c5fc2df9e9b"
            or sha(prior.OUT)!=json.loads(PLAN.read_bytes())["parent"]):
        raise ValueError("Protocol changed")
    original = json.loads(gzip.decompress(prior.OUT.read_bytes()))
    if sha(prior.__file__)!=original["script"] or sha(prior.m.__file__)!=original["worker"]:
        raise ValueError("Original code changed")
    for row,case in zip(original["stages"],("r16-isolated","r16-loaded","r20-isolated","r20-loaded"),strict=True):
        root = Path("datasets/ring-decay")/case
        if (sha(root/"run.json")!=row["receipt"]
                or sha(root/"samples.npy")!=json.loads((root/"run.json").read_bytes())["samples"]):
            raise ValueError("Changed native data")
        yield np.load(root/"samples.npy",allow_pickle=False)


def save(path,data):
    raw = json.dumps(data,allow_nan=False,separators=(",",":")).encode()
    with path.open("xb") as out:
        out.write(gzip.compress(raw,mtime=0))
    return sha256(raw).hexdigest()


if __name__=="__main__":
    import scipy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("details",type=Path)
    args = parser.parse_args()
    report,detail = evaluate(inputs())
    report.update(protocol=sha(PLAN),script=sha(__file__),numpy=np.__version__,scipy=scipy.__version__,
                  detail_sha256=save(args.details,detail))
    save(args.output,report)
    print(report)
