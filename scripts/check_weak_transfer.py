"""Weak guided pole extraction after joint wave matching."""
import json
from pathlib import Path

import numpy as np

from scripts import check_weak_admittance as w
from scripts.check_weak_poles import DOC,digest

P=DOC/"vector-eme-weak-transfer-protocol.json"


def read(p,key):
    if digest(p)!=key:raise ValueError(p)
    return p


def solve(r,d):
    from scipy.sparse import eye
    from scipy.sparse.linalg import splu
    from importlib.util import module_from_spec
    m=module_from_spec(w.__spec__)
    m.__loader__.exec_module(m)
    m.R,m.N=r,6*r
    if r==24:
        p=Path("datasets/vector-mode-eme/open-step/r24-p0.5/arrays.npz")
        with np.load(read(p,d["original_matrix_sha256"])) as a:
            f=np.stack([a[k][:,:,1:].reshape(6,-1) for k in "EH"],axis=1)
            beta=a["beta"].ravel()
    else:
        f,beta=[],[]
        for row in d["native_modes"]:
            b=row["binding"]
            p=w.RAW/f"side{b['side']}-mode{b['mode']}"/"fields.npz"
            if not all(row["gates"].values()):raise ValueError(p)
            with np.load(read(p,row["arrays_sha256"])) as a:
                f.append(np.stack([a[k][1:].ravel() for k in "EH"])*complex(*row["phase_gauge"]))
                beta.append(a["beta"].item())
    e,h=np.linalg.norm(f,axis=(0,2))
    p=f[2::3]
    beta=beta[2::3]
    widths=.5,.46
    diff=list(map(m.split,p[0]-p[1]))
    pair,c=zip(*(m.extend(*u,*diff) for u in zip(widths,p)))
    v,qr=m.floors(pair,e/h)
    (a,b),(j,k)=pair
    u=np.block([[a,-j],[-e/h*b,-e/h*k]])
    y=u[:,[0,5]].copy()
    y[:len(a)]*=-1
    x,_,_,sv=np.linalg.lstsq(u,y,rcond=1e-11)
    ratio=sv[-1]/sv[0]
    if ratio<1e-10:raise ValueError("Dependent interface")
    n=(np.arange(m.N)/m.N-.5)*6
    s,t=[1+3j*np.maximum(2*abs(z)-5,0)**3 for z in (n,n+.5/r)]
    sy,sz=np.outer(t,s).ravel(),np.outer(s,t).ravel()
    S,W,checks=[],[],[]
    for width,g,(e,h),(a,b),x0 in zip(widths,beta,p,pair,np.vsplit(x,2)):
        u,vh=a@x0,b@x0
        ey,ez=np.split(e,2)
        hy,hz=np.split(h,2)
        ce,ch=np.r_[sy*hz,-sz*hy],np.r_[-sz*ez,sy*ey]
        W.append(ce@e)
        z=ce@u/W[-1]
        S.append(z)
        q,a,b=m.blocks(width)
        lu=splu(((a@b).T-g*g*(1+1e-7j)*eye(a.shape[0])).tocsc())
        t=q.T@e.conj()
        for _ in range(3):t=lu.solve(t)
        l=q@t
        checks.extend([max(abs(z-ch@vh/W[-1])),max(abs(z-l@u/(l@e)))])
    z=np.array(W)*np.diag(np.array(S)[:,::-1])
    asym=abs(z[0]-z[1])/max(abs(z))
    a=v["joint"]
    ok=a[-1] and qr<=1e-9 and np.all(np.array(c)<=[1e-6,1e-6,1e-7]) and max(checks)<=1e-7 and asym<=.02
    sm=S*np.exp(1j*np.add.outer(beta,beta)*np.array([0,1,1.25,20])[:,None,None])
    return sm,dict(joint=a,qr=qr,ratio=ratio,controls=np.max(c,axis=0).tolist(),
                   dual=max(checks),reciprocity=asym,pass_all=bool(ok))


def score(s,row,i):
    t,r=s[1-i,i],s[i,i]
    b=complex(*row["Meep_r"])
    a=[row["calibrated_modal_T"]-abs(t)**2,np.angle(complex(*row["Meep_t"])/t),
       abs(b-r),abs(abs(b)-abs(r))/max(abs(r),1e-12)]
    ok=all(row["criteria"][k] for k in ("launch","aperture_t","late")) and abs(b)>3*row["reflection_floor"]
    return dict(dT_phase_dr_rel=a,pass_meep=bool(ok and np.all(np.abs(a)<=[.02,.08,.01,.25])))


def run():
    p=json.loads(P.read_bytes())
    read(Path(w.__file__),p["model"])
    read(Path(w.op.__file__),json.loads(w.PLAN.read_bytes())["operator"])
    step=json.loads(read(DOC/"vector-eme-third-meep-step-r32.json",p["step"]).read_bytes())
    d=json.loads(read(DOC/"vector-eme-matched-third-r32.json",step["matched_EME_sha256"]).read_bytes())
    x,a=solve(24,d)
    y,b=solve(32,d)
    s=y[2]
    delta=np.max(abs(x-y),axis=(1,2))
    return dict(protocol=digest(P),script=digest(Path(__file__)),r24=a,r32=b,
                mesh=delta.tolist(),stable=bool(max(delta)<=.02),S125_re_im=[s.real.tolist(),s.imag.tolist()],
                comparisons=[score(s,v,i) for i,v in enumerate(step["third_channel"])])


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),allow_nan=False))
