"""Discrete Yee prediction and centre/edge de-embedding for the thermal film."""
import gzip
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scripts import stagger_mat01 as s, score_temperature_mat01 as old

f,t = s.f,s.t
CASES = list(product((0,.5,1),(0,1),repeat=2))


def discrete(x, models, r, profile):
    """Ex recurrence for exp(-i wt). Interface fractions of epsilon_inf contrast and poles."""
    a,b,c,d = profile
    m = round(t.THICKNESS*r)
    dt = .5/r
    u = 2*np.pi/x
    w = 2*np.sin(u*dt/2)/dt
    k = np.sin(u*dt)/dt
    bg = np.array([p["epsilon_inf"] for p in models])[:,None]
    chi = np.array([sum(p["delta_epsilon"]*(2*np.pi*p["resonance_per_um"])**2/
            ((2*np.pi*p["resonance_per_um"])**2-w*w-2j*np.pi*k*p["gamma_per_um"])
            for p in v["poles"]) for v in models])
    left,right = 2*np.arcsin(w/(2*r)),2*np.arcsin(w*t.NS/(2*r))
    # Two linearly independent solutions driven from the left with opposite signs.
    prev = np.exp(1j*left[:,None]*[-1,1])
    now = np.ones_like(prev)
    for j in range(m+1):
        eps = (1+(bg-1)*a+b*chi if j==0 else
               t.NS**2+(bg-t.NS**2)*c+d*chi if j==m else bg+chi)
        prev,now = now,(2-(w/r)**2*eps)[...,None]*now-prev
    residual = now-prev*np.exp(1j*right[:,None])
    rho = -residual[...,0]/residual[...,1]
    tau = prev[...,0]+rho*prev[...,1]
    return np.stack([rho*np.exp(2j*left*r),tau*np.exp(1j*(left*r+right*(r-m)))],axis=-1)


def mesh(root, d, r):
    folder = root/f"stagger{r}"
    files = [folder/f"{i}.npy" for i in range(21)]
    if json.loads((folder/"run.json").read_bytes())!=dict(plan=s.PIN,library=f.LIBRARY,
            worker=f.sha(s.__file__),parts={v.name:f.sha(v) for v in files}):
        raise ValueError("Changed stagger runs")
    q = np.array([np.load(v) for v in files])
    drift = abs((q[:,2:6]-q[:,6:])/q[0,2:6]).max()
    x = np.array(d["wave"])
    obs = q[1:].reshape(4,5,10,20)
    R,T = -obs[:,:,0].real/q[0,0].real,obs[:,:,1].real/q[0,0].real
    raw = obs[:,:,2:6].reshape(4,5,2,2,20)/q[0,[2,4],None,:]
    raw[:,:,:,0] -= 1
    raw = raw.swapaxes(-1,-2)
    errors,all_rows = [],[]
    for i,p in enumerate(s.PHASE):
        profiles = CASES if p is None else [(.5-p,.5-p,.5+p,.5+p)]
        errors.append([abs(discrete(x,d["models"],r,h)-raw[i,:,1]).max() for h in profiles])
        offset = (p or 0)/r
        lengths = [2*(1+offset),1+offset+(1-t.THICKNESS-offset)*t.NS]
        phases = np.exp(-2j*np.pi*np.array(lengths)/x[:,None])
        all_rows.append(np.concatenate([np.stack([R[i],T[i],1-R[i]-T[i]],axis=-1),
                             *(raw[i,:,j]*phases for j in (0,1))],axis=-1))
    v = np.array(all_rows)
    original,_ = old.native(root,x,r)
    np.testing.assert_allclose(v[0,:,:,:5],original,atol=1e-12,rtol=0)
    delta = abs(v[:,:,:,3:5]-v[:,:,:,5:7]).max((0,1,2))
    return v,dict(receipt=f.sha(folder/"run.json"),drift=drift,discrete=errors,stagger=delta)


def assess(root):
    if f.sha(s.PLAN)!=s.PIN or f.sha(t.PLAN.with_name("temperature-mat01.json.gz"))!=json.loads(
            s.PLAN.read_bytes())["baseline"] or f.sha(root/"temperature-freeze.json")!=t.FROZEN:
        raise ValueError("Protocol")
    d = json.loads((root/"temperature-freeze.json").read_bytes())
    goal = old.spectrum(np.array(d["wave"]),np.array(d["series"]["blend"]),d["models"])
    goal = goal[:,:,[0,1,2,3,4,3,4]]
    (low,m),(high,n) = [mesh(root,d,r) for r in (250,500)]
    a,b = abs(low-goal),abs(high-goal)
    matched = np.all(np.array([v["discrete"][0] for v in (m,n)])<=.0001,axis=0)
    y = np.array([t.table(root,i)[1] for i in range(5)])
    R = old.spectrum(np.array(d["wave"]),y,None)[:,:,0].real
    slopes = np.diff(np.dstack([y,R]),axis=0)/10
    spread = np.ptp(slopes,axis=0).min(axis=0)
    return dict(protocol=s.PIN,code=f.sha(__file__),coarse=m,fine=n,profiles=np.flatnonzero(matched),
                minimum_span=spread,negative=(slopes<0).sum(axis=1),
                maximum=b.max((1,2)),joint=((b<.002)&(b<a)).sum((1,2)),
                slopes=[old.slopes(goal[:,:,0].real,v[:,:,0].real,1e-5) for v in high])


if __name__=="__main__":
    report = assess(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("xb") as out:
        out.write(gzip.compress(t.encode(report),mtime=0))
