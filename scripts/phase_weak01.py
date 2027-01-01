"""Predict a discrete axial phase with the finite time and space steps."""
import sys
from unittest.mock import patch
import numpy as np
from scripts import map_weak01 as model
from scripts.map_weak01 import g


def tangential(sample,ey,ez,hz,minus_hy):
    """Ey and Hz share transverse positions, as do Ez and Hy."""
    return np.array([sample(ey,0),sample(ez,1),-sample(minus_hy,1),sample(hz,0)])


def predict(s,r,w,L,new=False):
    from scipy.interpolate import RegularGridInterpolator
    from check_third_meep_source import joint,external
    m = s.m
    d = s.stage(r)
    x = np.arange(r*L//2+1)/r
    dt = .5/r
    K = 2*np.sin(g.K*dt/2)/dt
    p = d/f"phase-{w}-{L}"
    raw,record = [p.with_suffix(suf) for suf in (".npz",".json")]
    key = dict(parent=s.key(),worker=m.sha(__file__),r=r,w=w,L=L)
    if not record.exists() and new:
        with patch.object(g,"K",K):
            u = g.yee(w/1000,x,x)
        with raw.open("xb") as f:
            np.savez_compressed(f,E=u.pop("E"),H=u.pop("H"))
        u["imag"] = float(u["index"].imag)
        u["index"] = float(u["index"].real)
        m.save(record,dict(**u,key=key,data=m.sha(raw)))
    a = m.read(record)
    if a["key"]!=key or a["data"]!=m.sha(raw):
        raise ValueError("Prediction identity")

    t = np.arange(-50,51)/20
    def sample(v,i):
        axes = (g.mid(x),x[:-1])
        z = RegularGridInterpolator(axes[::-1] if i else axes,v.reshape(len(x)-1,-1),
                                     fill_value=0,bounds_error=False)
        y = z(tuple(np.meshgrid(abs(t),abs(t),indexing="ij")))
        return y*(np.sign(t) if i else np.sign(t)[:,None])
    with np.load(raw) as f:
        ey,ez = np.split(f["E"],3)[1:]
        hz,mhy = np.split(f["H"],2)
        field = joint(tangential(sample,ey,ez,hz,mhy))
        with patch.object(g,"K",K):
            (A,B,_),scale,*_ = s.q.s.blocks(x,x,w/1000,False)
        u,v = np.r_[ey,ez]*scale,np.r_[hz,mhy]*scale
        beta = a["index"]*K
        residual = max(np.linalg.norm(y-z)/np.linalg.norm(z)
                       for y,z in ((A@v,beta*u),(B@u,beta*v)))
        np.testing.assert_allclose(2*(u@v),a["flux"],rtol=1e-12,atol=0)
    refs = [[joint(v) for v in external(q,w/1000,t)] for q in (m.EME,s.z.REF)]
    score = abs(np.asarray(refs).conj() @ field)
    match = min(score[:,2])
    margin = min(score[:,2]-score[:,:2].max(axis=1))
    n = 2*r*np.arcsin(a["index"]*K/(2*r))/g.K
    ok = (abs(a["imag"])<=1e-12 and a["flux"]>0 and abs(a["area"]-w*.00022)<=1e-12 and match>=.95 and margin>=.05
          and residual<=1e-7 and n>np.sqrt(g.B))
    return dict(id=m.sha(record),imag=a["imag"],n=n,match=match,margin=margin,flux=a["flux"],
                area=a["area"],residual=residual,ok=bool(ok))


if __name__=="__main__":
    r,w,L = map(int,sys.argv[1:])
    with model.session() as (_,s,_,_):
        model.verify(s)
        if r not in s.R or w not in s.W or L not in (8,10):
            raise ValueError("Guide")
        print(predict(s,r,w,L,True))
