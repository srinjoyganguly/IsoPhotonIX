"""Supplement to cec3c0c, diagnostic only, preceding GPU acquisition.
Compute steady-state transmission independently by solving both terminated leads in a banded linear system.
Distinguish the registered stationary response at the near monitor from the first-arriving passage by cascading two
outgoing solves with one split near the centre of the uniform interior. No fit, timing edits or acceptance changes.
"""
import json,sys,gzip
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded
from scripts import measure_metric_straight as m
from scripts.measure_metric_taper_dispersion import vertical_beta
from scripts.metric_native_checkpoint import sha
D=Path(__file__).parent

def solve(x,b):
    h=np.diff(x)
    t=np.exp(2j*np.arcsin(h[[0,-1]]*b/2))
    # v[0]-t[0]*v[1]=0, v[-1]-t[-1]*v[-2]=1-t[-1]^2 imposes unit left-going illumination from +x.
    lo=np.r_[1/h[:-1],-t[1],0]
    hi=np.r_[0,-t[0],1/h[1:]]
    diag=np.r_[1,b*b*.5*(h[1:]+h[:-1])-1/h[:-1]-1/h[1:],1]
    u=np.zeros(len(x),complex);u[-1]=1-t[1]**2
    v=solve_banded((1,1),np.array([hi,diag,lo]),u)
    r=v[-1]-1
    np.testing.assert_allclose(abs(r)**2+abs(v[0])**2*(t[0].imag/h[0])/(t[1].imag/h[-1]),1.,rtol=1.e-10)
    return v[0],r

def analysis(nm):
    x,z,inv,(a,b)=m.setup(nm)
    x=x[a:b+1]
    j=len(x)//2
    selected=(z[:-1]>=-1.45)&(z[:-1]<=1.71)
    def k(w):
        q=2*np.sin(np.pi*.299792458*.036/(w/1e3))/(.299792458*.036)
        return vertical_beta(z[:-1][selected],1/inv[1,selected].astype(float),q)
    parts=[]
    for wave in m.WAVES:
        beta=k(wave)
        t,r=solve(x,beta)
        np.testing.assert_allclose(t/(1+r),m.transfer(x,beta),atol=1e-10,rtol=0)
        t0,_=solve(x[:j+1],beta)
        t1,r1=solve(x[j:],beta)
        primary=t1*t0
        theta=2*np.arcsin(beta*.02)
        # Arrival estimates for near, far and far-join reflection returning to near. Group derivative with no time fit.
        w=wave+np.array([-.1,.1])
        g=np.array([2*np.arcsin(.5*np.diff(x)*k(y)) for y in w])
        delay=(g[0]-g[1])/(2*np.pi*.299792458*1000*(1/w[0]-1/w[1]))
        near=300*delay[0]
        far=near+delay.sum()
        echo=near+2*delay[:-50].sum()
        parts.append((primary/(1+r1),primary/(1-np.exp(1j*theta)*r1),primary,abs(r1),near,far,echo))
    e,h,l,r,near,far,echo=np.array(parts).T
    arrival=np.array([near,far,echo]).real
    return (e,h,l),dict(delay_fs=np.round(arrival,5).tolist(),right_near_abs=np.round(r.real,9).tolist())

def predict():
    (u,fo),(v,fi)=[analysis(nm) for nm in (40,30)]
    e,h,l=np.array(v)/np.array(u)
    return dict(control=sha(Path(__file__)),forecast=sha(m.FORECAST),coarse=fo,fine=fi,
        shift=np.angle(e).tolist(),squared_ratio=(abs(e)**2).tolist(),left=np.angle(l).tolist(),
        left_squared_ratio=(abs(l)**2).tolist(),E_minus_H=np.angle(e/h).tolist())

if __name__=="__main__":
    print(json.dumps(predict(),allow_nan=False))
