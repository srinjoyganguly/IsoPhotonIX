"""Full transmitted spectra for finite collection of thermal diffraction."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
from scripts import score_diffraction_si30 as prev

w, g = prev.w, prev.g
PLAN = w.PLAN.with_name("pupil-mat01-plan.json")
PIN = "1f97daa9164f1455a6ae8e54c4d5d9f18e53b29468e662b30d2d13fd15764293"
J = np.arange(-38,39)
MESH = ((64,64),(192,128))


def history():
    spec = json.loads(PLAN.read_bytes())
    file = PLAN.with_name("diffraction-si30.json.gz")
    if g.digest(PLAN)!=PIN or g.digest(w.__file__)!=spec["solver"] or g.digest(file)!=spec["prior"]:
        raise ValueError("Pupil registration")
    prior = json.loads(gzip.decompress(file.read_bytes()))
    seal = w.PLAN.with_name("diffraction-si30-seal.json")
    if g.digest(prev.__file__)!=prior["code"] or g.digest(seal)!=prior["seal"]:
        raise ValueError("Reference changed")
    return prior,json.loads(seal.read_bytes())


def layer(index,rise,u,m,audit=False):
    count = m*32
    eps = index(300+rise*(1+u*np.cos(2*np.pi*np.arange(count)/count)))**2
    order = np.arange(-m,m+1)
    y = np.sqrt(1-(w.Q*order)**2+0j)
    if not np.array_equal(order[y.real>0],J):
        raise ArithmeticError("Incorrect propagating order count")
    fourier = np.fft.fft(eps)/count
    material = fourier[order[:,None]-order]
    values,V = np.linalg.eig(material-np.diag((w.Q*order)**2))
    k = np.sqrt(values)
    if np.any(k.imag<0):
        raise ArithmeticError("Nonphysical branch")
    phase = np.exp(1j*w.H*k)
    # Add/subtract the two interface equations. Two columns excite orders 0 and 1.
    incident = (order[:,None]==np.arange(2)).astype(float)
    rhs = 2*y[:,None]*incident
    a = (y[:,None]+k)*V
    b = (y[:,None]-k)*V*phase
    even,odd = np.linalg.solve(a+b,rhs),np.linalg.solve(a-b,rhs)
    f,h = (even+odd)/2,(even-odd)/2
    t = V@(phase[:,None]*f+h)
    reciprocity = abs(t[m+1,0]*np.sqrt(y[m+1])-t[m,1]/np.sqrt(y[m+1]))
    special = []
    if audit:
        # Independent absorption integral directly in real space.
        r = V@(f[:,0]+phase*h[:,0])-incident[:,0]
        z,weights = np.polynomial.legendre.leggauss(80)
        z = (1+z)/2
        field = np.zeros((count,len(z)),complex)
        field[order] = V@(f[:,0,None]*np.exp(1j*w.H*np.outer(k,z))+
                          h[:,0,None]*np.exp(1j*w.H*np.outer(k,1-z)))
        real_space = np.fft.ifft(field,axis=0)*count
        absorption = w.H/2*(eps.imag@abs(real_space)**2)@weights/count
        balance = float(y.real@(abs(r)**2+abs(t[:,0])**2)+absorption)
        special.append(abs(balance-1))
    return t[y.real>0,0],float(reciprocity),special


def cases():
    for linear in (0,1):
        for rise in w.RISES:
            for mesh,n in MESH:
                yield linear,rise,mesh,n


def read(path,case):
    with np.load(path) as sample:
        if (str(sample["plan"])!=PIN or str(sample["script"])!=g.digest(__file__)
                or tuple(sample["case"])!=case):
            raise ValueError("Changed acquisition")
        field = sample["amplitudes"]
        checks = sample["checks"]
    if (field.shape!=(case[3]+1,len(J)) or checks.shape!=(2,) or
            not np.isfinite(field).all() or not np.isfinite(checks).all()):
        raise ValueError("Invalid spectrum")
    return field,checks


def acquire(optics,dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or len(os.sched_getaffinity(0))!=1:
        raise ValueError("Use one CPU, GPU hidden")
    _,seal = history()
    dest.mkdir(exist_ok=True)
    for i, case in enumerate(cases()):
        linear,rise,m,n = case
        path = dest/f"field{i}.npz"
        if not path.exists():
            index = w.law(optics,linear)
            if w.seal(index)!=seal["curves"][linear]:
                raise ValueError("Different thermal law")
            rows = [layer(index,rise,j/n,m,j in (0,n//2,n)) for j in range(n+1)]
            amplitudes,reciprocal,errors = zip(*rows)
            checks = [max(reciprocal),max(sum(errors,[]))]
            with path.open("xb") as out:
                np.savez(out,case=case,plan=PIN,script=g.digest(__file__),
                         amplitudes=np.array(amplitudes),checks=checks)
        _,checks = read(path,case)
        print(case,g.digest(path),checks,flush=True)


if __name__=="__main__":
    acquire(*map(Path,sys.argv[1:3]))
