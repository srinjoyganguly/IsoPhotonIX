"""Spatial and delayed response controls for the registered grating comparison."""
import json
from pathlib import Path
import numpy as np

from scripts import verify_metric_axial30 as v
from scripts.measure_metric_straight import ROOT

PLAN=v.DOC/"finite-fiber-axial-local-protocol.json"


def profile(old,new,area,gain):
    # balance E and H separately, favouring neither. Dimension order is t,w,E/H,c,y,z.
    def inner(a,b):
        return (a.conj()*b*area).sum((-3,-2,-1))
    def drift(a):
        d=np.diff(a,axis=0)
        return np.sqrt((inner(d,d)/inner(a[1:],a[1:])).real.mean(-1)).max(0)
    x,y=old[-1],new[-1]
    def dot(a,b):
        return (inner(a,b)/inner(y,y)).mean(-1)
    c=dot(x,y)/dot(x,x)
    def error(coeff):
        r=y-coeff[:,None,None,None,None]*x
        return np.sqrt(dot(r,r).real)
    minimum=error(c)
    v.close(minimum**2,1-abs(dot(x,y))**2/dot(x,x))
    return dict(minimum=minimum,guide=error(gain),drift=[drift(old),drift(new)])


def evaluate(root):
    plan=v.read(PLAN)
    if v.sha(Path(v.__file__))!=plan["check"]:
        raise ValueError("Projection changed")
    base=v.read(v.DOC/"finite-fiber-collection.json.gz",plan["collection"])
    r=v.read(v.DOC/"finite-fiber-axial30.json.gz",plan["axial"])
    files=[]
    refs=[]
    for sub,binding in [("collection/upper-wide",base["timings"]),("axial30/taper-inner-30nm",r["timing"])]:
        for role in ("reference","device"):
            file=root/sub/f"native/tidy3d-mirror-y-20nm-{role}-run-gpu.json"
            md=v.read_stage(file,binding[role])
            with np.load(file.with_suffix(".npz")) as d:
                if not refs:
                    axes=[d[k] for k in v.AXES]
                for k,a in zip(v.AXES,axes):
                    np.testing.assert_array_equal(d[k],a)
                if role=="reference":
                    refs.append(d["upper"][-1,...,0].astype(complex))
                else:
                    v.close(md["window_fs"],r["window_fs"])
                    files.append(file.with_suffix(".npz"))
    x,y,u,z,wave=axes
    beam=v.area(x,y)
    i,=np.flatnonzero(x==base["x_edges_um"][1])
    probes=[]
    gains=[]
    for ref,epoch in zip(refs,[r["original"],r["refined"]]):
        g=np.array([v.phase(f[:,i:],x[i:-1],y[:-1],w,.04) for f,w in zip(ref,wave)])
        p=np.array([-v.flux(f[:3],f[3:].conj(),2,beam).real/2 for f in ref])
        v.close(p,epoch["incident_power"])
        a=epoch["spectrum"]["s21"]
        gains.append((a["real"]+1j*np.array(a["imag"]))*np.sqrt(p)*g)
        # Bilinear return, no complex conjugation. Incident self term vanishes.
        kernel=ref[:,[4,3,1,0]]*np.array([-1,1,-1,1])[None,:,None,None]*beam
        probes.append(kernel/(4*p*g**2)[:,None,None,None])
    returns=[]
    ports=[]
    for j,file in enumerate(files):
        with np.load(file) as d:
            f=d["output"][-3:,:,:,0]
            ports.append(f[:,:,[1,2,4,5]].reshape(3,5,2,2,*f.shape[-2:]).astype(complex))
            a=np.array([np.einsum("wcij,rwcij->rw",frame[...,0][:,[0,1,3,4]],probes)
                        for frame in d["upper"]])
            b=r[("original","refined")[j]]["spectrum"]["s11"]
            v.close(a[-1,j],b["real"]+1j*np.array(b["imag"]))
            returns.append(a)
    t=np.array(r["window_fs"])
    delta=returns[1]-returns[0]
    idx=[2,7,9,10,-3,-2,-1]  # Also retain 1440 and 1560 fs after seeing first crossing.
    failed=~np.array(r["axial"]["direct"]["weak_return"]["amplitude_pass"])
    fraction=(delta[idx]/delta[-1]).real
    first=np.where(abs(delta)>.005,t[:,None,None],np.inf).min(0)
    return dict(plan=v.sha(PLAN),script=v.sha(Path(__file__)),wave_um=wave,
        output=profile(*ports,v.area(u,z,True),gains[1]/gains[0]),reference_nm=[40,30],
        first_fs=np.where(np.isfinite(first),first,None),windows_fs=t[idx],magnitude=abs(delta[idx]),
        fraction=fraction,late_majority=bool(failed.any() and (fraction[0,:,failed]<.5).all()))


if __name__=="__main__":
    print(json.dumps(evaluate(ROOT),default=lambda a:np.round(a,10).tolist()
        if a.dtype!=object else a.tolist(),allow_nan=False,separators=(",",":")))
