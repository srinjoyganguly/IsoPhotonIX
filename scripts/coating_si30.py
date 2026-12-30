"""Constrained coating design at normal and oblique incidence. Lengths in µm."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import coating_adjoint as c
from scripts.refine_coating import sha

PLAN = c.PLAN.with_name("coating-si30-protocol.json")
CAP = .350
NOISE = np.hypot(.003,.002)
LOW = .06+3.5*NOISE
TOTAL = CAP-3.5*np.hypot(3*.003,np.sqrt(3)*.002)
SLACK = TOTAL-3*LOW
LIMITS = [.002,.01]
WEIGHTS = np.linspace([1.,0.],[0.,1.],9)


def inputs():
    p = json.loads(PLAN.read_bytes())
    old = PLAN.with_name("coating-margin.json")
    if (sha(PLAN)!="de411e0ff792e331d85c7326545e610509959409b3796bc6b6767ba6150cefdf"
            or sha(old)!=p["parent"]
            or sha(c.PLAN)!="be1f477a556d8abdc9a25c2ce3aa16f01470d0d3071304dcd6ba1f6671dc5179"
            or sha(c.__file__)!="b83e2f5f236e35f05488e214d84028a7b51522bc6ceb70b3948125307c6d09a2"):
        raise ValueError("Unregistered design")
    prior = json.loads(c.PLAN.read_bytes())
    return (np.array(prior["indices"]),prior["training"],
            np.array(json.loads(old.read_bytes())["cases"]["margin"]["d_um"]))


def objective(n,d,w,deg,tm):
    # Tangential electric-field amplitudes. Preserve phase by changing
    # apparent thickness when passing TM admittances to the scalar adjoint.
    transverse = n[0]*np.sin(np.deg2rad(deg))
    if not 0<=deg<90 or np.any(n<=transverse):
        raise ValueError("Require propagating modes")
    axial = np.sqrt(n**2-transverse**2)
    adm = n**2/axial if tm else axial
    scale = axial[1:-1]/adm[1:-1]
    power,g = c.adjoint(adm,d*scale,w)
    return power,g*scale


def matrix(n,d,w,deg,tm):
    # Independent characteristic matrices. E,H normalised at transmitted face.
    sine = n[0]*np.sin(np.radians(deg))/n
    if not 0<=deg<90 or np.any(sine>=1):
        raise ValueError("Require propagating modes")
    cos = np.cos(np.arcsin(sine))
    y = n/cos if tm else n*cos
    e,h = 1.,y[-1]
    for i in range(len(n)-2,0,-1):
        phase = 2*np.pi*n[i]*cos[i]*np.asarray(d)[...,i-1,None]/w
        a,b = np.cos(phase),-1j*np.sin(phase)
        e,h = a*e+b*h/y[i],b*e*y[i]+a*h
    z = y[0]*e+h
    return abs((y[0]*e-h)/z)**2,4*y[0]*y[-1]/abs(z)**2


def means(n,d,w):
    return np.stack([sum(matrix(n,d,w,t,tm)[0].mean(-1) for tm in [False,True])/2
                     for t in [0,45]],axis=-1)


def project(x):
    # Upper per-layer margin is redundant given the total and two lower bounds.
    v = np.maximum(x-LOW,0.)
    if v.sum()<=SLACK:
        return v+LOW
    threshold = np.max((np.sort(v)[::-1].cumsum()-SLACK)/np.arange(1,4))
    return LOW+np.maximum(v-threshold,0.)


def search(n,d,w,weight):
    def f(x):
        channels = [objective(n,x,w,t,tm) for t,tm in ((0,False),(45,False),(45,True))]
        a = [weight[0],weight[1]/2,weight[1]/2]
        return a@np.array([r.mean() for r,g in channels]),a@np.array([g for r,g in channels])
    x = d.copy()
    value,g = f(x)
    for it in range(501):
        residual = np.max(abs(project(x-g)-x))
        if residual<1e-8 or it==500:
            break
        step = .25
        while step>1e-14:
            trial = project(x-step*g)
            val,grad = f(trial)
            if val<=value+1e-4*g@(trial-x):
                value,g,x = val,grad,trial
                break
            step /= 2
        else:
            break
    return x,it,residual


def audit(n,designs,w):
    err = []
    for d in designs:
        for deg in (0,45):
            for tm in (False,True):
                r,g = objective(n,d,w,deg,tm)
                def solve(x):
                    return matrix(n,x,w,deg,tm)
                R,T = solve(d)
                def diff(step):
                    delta = np.eye(3)*step
                    return (solve(d+delta)[0]-solve(d-delta)[0]).mean(-1)/(2*step)-g
                err.append([np.max(abs(z)) for z in (r-R,R+T-1,diff(1e-5),diff(2.5e-6))])
    return np.max(err,0)


def freeze():
    n,w,prior = inputs()
    grid = LOW+SLACK/64*np.asarray([(i,j,k) for i in range(65) for j in range(65-i)
                                   for k in range(65-i-j)])
    train = means(n,grid,w)
    seeds = grid[(train@WEIGHTS.T).argmin(0)]
    points,steps,res = zip(*(search(n,d,w,a) for d,a in zip(seeds,WEIGHTS)))
    designs = np.vstack([points,seeds,prior])
    values = means(n,designs,w)
    worst = (values[:9]/LIMITS).max(1)
    err = audit(n,designs,w)
    feasible = np.max(abs(designs-np.array(list(map(project,designs)))))<=1e-12
    valid = feasible and max(res)<=1e-6 and np.all(err<=[1e-11,1e-11,2e-6,2e-7])
    return dict(protocol=sha(PLAN),script=sha(__file__),numpy=np.__version__,grid=len(grid),
                order="Nine refined by increasing oblique weight, nine grid seeds, prior margin",
                total=TOTAL,d=designs.tolist(),means=values.tolist(),steps=steps,residual=res,
                maximum_errors=err.tolist(),feasible=bool(feasible),valid=bool(valid),
                chosen=int(np.argmin(worst)))


def save(path,data):
    with path.open("xb") as file:
        encoded = json.dumps(data,allow_nan=False,separators=(",",":")).encode()
        file.write(gzip.compress(encoded,mtime=0))
    print(data)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    save(p.parse_args().output,freeze())
