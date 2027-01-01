"""Test fixed-frequency leakage into the loaded ring's weak transverse line."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from scripts import parity_mat01 as p

q, f = p.q, p.f
PLAN = p.a.PLAN.with_name("leak-mat01-plan.json")
PIN = "af0ea728cab0266133e41fd4ced4bbc9fd79913655047fb7e770e5f80b8da5cc"


def poles():
    plan = json.loads(PLAN.read_bytes())
    src = PLAN.with_name("offset-si30.json.gz")
    if f.sha(PLAN)!=PIN or f.sha(p.__file__)!=plan["profiles"] or f.sha(src)!=plan["offset"]:
        raise ValueError("Changed inputs")
    detail = gzip.decompress((q.FLUX.parent/"offset-detail-main.json.gz").read_bytes())
    if sha256(detail).hexdigest()!=json.loads(gzip.decompress(src.read_bytes()))["detail_sha256"]:
        raise ValueError("Changed poles")
    data = json.loads(detail)
    out = np.array([[v["poles"][0][:2] for v in data[str(r)]["fields"][1]] for r in (24,32)])
    if out.shape!=(2,3,2,2,2) or not np.isfinite(out).all():
        raise ValueError("Missing estimator")
    return out


def matrix(t, lines):
    v = np.exp(-t[:,None]*lines[:,1]/2)
    phase = 2*np.pi*t[:,None]*lines[:,0]
    return np.column_stack((np.ones(len(t)),np.stack((v*np.cos(phase),v*np.sin(phase)), axis=2).reshape(-1,4)))


def phasor(coeff):
    return p.split(coeff[1::2]+1j*coeff[2::2])


def squared(field, w):
    return p.dot(field,field,w).real


def trial(field,w,start,lines):
    # Fit all original channels. Group the residual by reflection, plane and E/H.
    first = 8*start
    train = slice(first,first+801)
    held = slice(first-160,first) if start==60 else slice(first+801,first+961)
    t = np.arange(len(field))/8
    fixed = p.design(t)
    mat = fixed if lines is None else matrix(t-start, lines)
    values = field.reshape(len(t),-1)
    coeff = np.linalg.pinv(mat[train])@values[train]
    direct = np.linalg.pinv(fixed[train])
    conversion = direct@mat[train]
    projected = np.zeros_like(coeff)
    errors = []
    for j, block in enumerate((train,held)):
        energy = np.zeros((2,2,2,2))
        for begin in range(block.start,block.stop,32):
            end = min(begin+32,block.stop)
            raw = field[begin:end]
            residual = values[begin:end]-mat[begin:end]@coeff
            if j==0:
                projected += direct[:,begin-first:end-first]@residual
            for i,trace in enumerate((raw,residual.reshape(raw.shape))):
                energy[i] += squared(p.split(trace),w).sum(axis=0)
        if np.any(energy[0]<=0):
            raise ValueError("Dark channel")
        errors.append(np.sqrt(energy[1]/energy[0]))
    shape = (5,*field.shape[1:])
    pieces = [conversion[:,i]@coeff[i] for i in (slice(0,1),slice(1,3),slice(3,5))]
    check = np.linalg.norm(sum(pieces)+projected-direct@values[train])/np.linalg.norm(values[train])
    if not check<=1e-10:
        raise ArithmeticError("Failed linear decomposition")
    return phasor(coeff.reshape(shape)), np.array(errors), phasor(pieces[1].reshape(shape))[1], check


def synthetic(all_lines):
    rng = np.random.default_rng(642673)
    t = np.arange(1283)/8
    worst = np.zeros(3)
    for mesh in all_lines:
        for start,estimators in zip(q.STARTS,mesh,strict=True):
            for lines in estimators:
                coeff = rng.normal(size=(5,2,4,5,3))
                coeff[3:] *= .02
                expected = phasor(coeff)
                signal = q.old.p.basis(t-start,lines)@coeff[1:].reshape(4,-1)
                field = signal.reshape(len(t),*coeff.shape[1:])+coeff[0]
                got,errors,_,check = trial(field,np.ones((5,3)),start,lines)
                worst = np.maximum(worst,[abs(got-expected).max()/abs(expected).max(),errors.max(),check])
    if not np.all(worst<=1e-10):
        raise ArithmeticError("Exact controls")
    return worst


def profiles(waves,basis,w):
    return np.array([[p.shape(waves[i,j],*basis[j,freq],w) for j in (0,1)]
                     for i,freq in enumerate((.64,.67))])


def measure(root,r,reference,lines):
    grid,_,_ = q.basis(root,r)
    w = grid[2]
    basis,_ = p.modes(root,r,grid)
    _,field,_,receipt = p.capture(root,r,"loaded",grid,False)
    if receipt!=reference["trace"]:
        raise ValueError("Loaded record")
    records = []
    for i,start in enumerate(q.STARTS):
        fixed,base,_,_ = trial(field,w,start,None)
        np.testing.assert_allclose(base[0],reference["residual"][i],rtol=0,atol=1e-10)
        np.testing.assert_allclose(profiles(fixed,basis,w),reference["tests"][i],rtol=0,atol=1e-10)
        fits = []
        for test in lines[i]:
            adjusted,error,lower,check = trial(field,w,start,test)
            upper = fixed[1]
            retained = np.sqrt(squared(upper-lower,w)/squared(upper,w))
            shape = profiles(adjusted,basis,w)
            fields = (error[0]<=.15)&(error[1]<=.05)&(error[1]<=base[1])
            fits.append(dict(norm=retained,check=check,error=error,fields=fields,shape=shape,
                             modes=p.fits(shape),dominant=retained<=.5))
        records.append(dict(fixed=base,adjusted=fits))
    return records


def run(root,path):
    lines = poles()
    controls = synthetic(lines)
    data = json.loads(gzip.decompress(path.read_bytes()))
    if data["code"]!=f.sha(p.__file__) or data["plan"]!=p.l.PIN:
        raise ValueError("Changed parity analysis")
    records = [measure(root,r,data["records"][i]["loads"][1],lines[i]) for i,r in enumerate((24,32))]
    gates = {key:all(np.all(fit[key]) for mesh in records for row in mesh for fit in row["adjusted"])
             for key in ("fields","modes","dominant")}
    return dict(plan=PIN,script=f.sha(__file__),profiles=f.sha(path),synthetic=controls,records=records,
                tests=gates,qualified=bool(all(gates.values()) and data["passed"]))


if __name__=="__main__":
    output = run(Path(sys.argv[1]),Path(sys.argv[2]))
    raw = json.dumps(output,allow_nan=False,separators=(",",":"),default=lambda v:v.tolist())
    with Path(sys.argv[3]).open("xb") as out:
        out.write(gzip.compress(raw.encode(),mtime=0))
