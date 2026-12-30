"""Bound 45-degree mean R over the entire allowed thickness simplex."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from scripts import score_coating_si30 as s

m = s.m
PLAN = m.PLAN.with_name("coating-si30-bound-protocol.json")


def bound(n,d,w,h):
    # Rotation and z -> (f+z)/(1+fz) for real |f|<1 preserve the path
    # element |dz|/(1-|z|²). Interface i moves zero by atanh |f_i|.
    # Triangle inequality thus bounds each suffix amplitude by rho.
    # Rotating it by dφ costs <= rho |dφ|/(1-rho²), also an upper
    # bound on Euclidean displacement after all preceding interfaces.
    axial = np.sqrt(n*n-.5)  # vacuum input, 45 degrees
    estimates = []
    err = 0.
    for tm,y in enumerate((axial,n*n/axial)):
        f = (y[:-1]-y[1:])/(y[:-1]+y[1:])
        rho = np.tanh(np.cumsum(np.arctanh(abs(f[:0:-1])))[::-1])
        phase = (4j*np.pi*axial[1:-1,None])/w
        delta = h*((rho/(1-rho**2))@abs(phase))
        r = f[-1]
        for j in (2,1,0):
            z = r*np.exp(phase[j]*d[:,j,None])
            r = (z+f[j])/(1+f[j]*z)
        R,T = m.matrix(n,d,w,45,tm)
        e = np.max([abs(R+T-1),abs(R-abs(r)**2)])
        if not e<=1e-11:
            raise ValueError("Power mismatch")
        err = max(err,e)
        estimates.append(np.maximum(abs(r)-delta-1e-8,0)**2)
    return np.mean(estimates,axis=(0,2)),err


def certify():
    n,w,_ = m.inputs()
    s.read()
    result = m.PLAN.with_name("coating-si30-validation.json.gz")
    if (m.sha(PLAN)!="be519a4cd11e41e88e5cd58667c3f3cd333dffac4b162b6e85d619c885d4c9f8"
            or m.sha(result)!=json.loads(PLAN.read_bytes())["parent"]):
        raise ValueError("Protocol changed")
    offsets = np.array(list(product((0,1),repeat=3)))
    cells = np.zeros((1,3),int)
    trace = []
    floor,err = 1.,0.
    for depth in range(15):
        h = m.SLACK/(2**(depth+1))
        live = []
        for i in range(0,len(cells),4096):
            group = cells[i:i+4096]
            value,e = bound(n,m.LOW+(2*group+1)*h,w,h)
            err = max(err,e)
            keep = value<=.010001
            if not np.all(keep):
                floor = min(floor,np.min(value[~keep]))
            live.append(group[keep])
        left = np.vstack(live)
        trace.append((len(cells),len(left)))
        if not len(left) or depth==14:
            break
        children = (2*left[:,None]+offsets).reshape(-1,3)
        cells = children[children.sum(1)<=2**(depth+1)]
    return dict(plan=m.sha(PLAN),script=m.sha(__file__),design=s.PIN,
                examined_kept=trace,error=err,lower=float(floor) if not len(left) else None)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    m.save(p.parse_args().output,certify())
