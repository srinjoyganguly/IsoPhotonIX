"""Recheck mode identity, loss and four-face power budgets on retained strip fields."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import measure_outgoing_strip as run, outgoing_strip as model
from scripts.check_lossy_balance import aperture, digest
from scripts.reduce_lossy_target import K0, balanced, contrast, identity, power_loss

EXTRA=run.RULE.with_name("vector-outgoing-contour.json")


def contour(e,h,eps,r,a,rate):
    """Telescope paired forward and backward curls over the unstretched square."""
    lo,hi=int(r*(1.5-a)),int(r*(1.5+a))
    s=slice(lo,hi)
    d=(e[1,s,s]*h[2,s,s].conj()-e[2,s,s]*h[1,s,s].conj()).real.sum()
    if d<=0:
        raise ValueError("Nonpositive interior axial power")
    material=K0*(eps[:,s,s].imag*abs(e[:,s,s])**2).sum()/d
    def side(i):
        y=e[2,i,s]*h[0,i-1,s].conj()-e[0,i,s]*h[2,i-1,s].conj()
        z=e[0,s,i]*h[1,s,i-1].conj()-e[1,s,i]*h[0,s,i-1].conj()
        return (y+z).real.sum()
    out=r*(side(hi)-side(lo))/d
    return [out,material,out+material-rate]


def bracket(n,r,ends):
    lo,hi=ends
    if [v["index"] for v in ends]!=[n.real-1e-6,n.real+1e-6]:
        raise ValueError("Different real-axis bracket")
    # The least attenuation occurs at zero real tangential wave number.
    gap=K0**2*(lo["index"]**2-model.B)
    alpha=r*model.decay(gap,r).real
    allowed=int(np.count_nonzero(gap+(2*r*np.sin(np.pi*np.fft.fftfreq(16*r)))**2<=0))
    # A below-line Ez wave has positive normal Poynting power on the outgoing branch.
    rad=model.decay(K0**2*model.B*(.8**2-1),r)
    current=np.exp(-rad).imag*r/K0
    ok=(n.imag==0 and gap>0 and allowed==0 and current>0 and abs(lo["negative"]-hi["negative"])==1
        and all(q["resolved"] and q["gap"]>q["congruence_error"]+
                (1+q["gram_error"])*q["image_norm"]+1e-10 for q in ends))
    return dict(inertia=[q["negative"] for q in ends],min_gap=min(q["gap"] for q in ends),
                max_error=max(q["congruence_error"] for q in ends),max_image=max(q["image_norm"] for q in ends),
                decay_per_um=alpha,channels=allowed,control=current,passed=bool(ok))


def stage(root,kind,w,r,k,hashes):
    folder=root/f"{kind}-{w}-{r}-{k}"
    receipt,path=folder/"receipt.json",folder/"fields.npz"
    row=json.loads(receipt.read_bytes())
    hashes.update(receipt.read_bytes())
    with np.load(path) as f:
        e,h,eps,beta=(f[key] for key in ("E","H","eps","beta"))
    if kind=="layer":
        g,p=run.settings(w,r,k)
        if (row["inputs"]!=dict(section=g,params=p) or row["array_sha256"]!=digest(path)
                or row["sources"]!={f:digest(Path(f)) for f in
                    ("backend/open_vector_modes.py","scripts/measure_open_vector_modes.py")}):
            raise ValueError("Layer source mismatch")
        e,h,beta=e[0],h[0],beta[0]
        obs,=row["modes"]
        n=complex(*obs["n_eff"])
        error=obs["residual"]
    else:
        c=row["config"]
        if (c!=dict(width_nm=w,r=r,k=k,cpu=c["cpu"],numpy=c["numpy"],protocol=digest(run.RULE),
                    worker=digest(Path(run.__file__)),solver=digest(Path(model.__file__)))
                or row["fields"]!=digest(path)):
            raise ValueError("Outgoing source mismatch")
        n=complex(*row["index"])
        error=max(row["residual"],*row["curls"])
    if abs(complex(beta)-K0*n)>1e-12 or any(q.shape!=(3,3*r,3*r) for q in (e,h,eps)):
        raise ValueError("Mode mismatch")
    rate=2*K0*n.imag
    faces=[contour(e,h,eps,r,a,rate) for a in (.75,1.)]
    drift=abs(eps-model.B-model.contrast(w,r,k)).max()
    test=dict(index=n.real,rate=rate,faces=faces,residual=error,tensor_drift=drift)
    ok=error<=1e-8 and drift<=1e-10 and max(abs(v[2]) for v in faces)<=1e-10
    if kind=="open":
        ok=ok and abs(row["balance"])<=1e-10
        if not k:
            test["bracket"]=bracket(n,r,row["endpoints"])
            ok=ok and test["bracket"]["passed"]
    test["passed"]=bool(ok)
    return n,aperture(e,h,r),test


def review(root):
    run.check()
    if json.loads(EXTRA.read_bytes())["parent"]!=digest(run.RULE):
        raise ValueError("Different study")
    hashes=hashlib.sha256()
    data,tests={},{}
    for w in run.WIDTHS:
        pairs={}
        for r in run.GRIDS:
            for kind in ("layer","open"):
                n,f,t=zip(*(stage(root,kind,w,r,k,hashes) for k in run.K),strict=True)
                score=balanced(*f)
                ok=identity([score])
                pairs[r,kind]=n,f,ok
                data[f"{w}-{r}-{kind}"]=dict(stages=t,overlap=score,identity=ok,
                    increment=power_loss(n) if ok else None)
        def pair(i,j,limit):
            a,x,va=pairs[i]
            b,y,vb=pairs[j]
            scores=[balanced(u,v) for u,v in zip(x,y,strict=True)]
            return dict(overlap=scores,**contrast(a,b,va and vb and identity(scores),limit))
        for r in run.GRIDS:
            tests[f"{w}-{r}"]=pair((r,"layer"),(r,"open"),.05)
        for kind in ("layer","open"):
            tests[f"{w}-{kind}"]=pair((40,kind),(56,kind),.03)
    return dict(protocol=digest(run.RULE),contour=digest(EXTRA),review=digest(Path(__file__)),
                worker=digest(Path(run.__file__)),solver=digest(Path(model.__file__)),
                receipts=hashes.hexdigest(),cases=data,tests=tests)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data=review(a.root)
    def view(v):
        if isinstance(v,dict):
            return {k:view(q) for k,q in v.items()}
        if isinstance(v,(tuple,list)):
            return [view(q) for q in v]
        return float(f"{v:.9g}") if isinstance(v,float) else v
    data["order"]="9 significant digits after decisions. k=0 then .001. Faces at .75 then 1 um: outward, material, sum minus index rate in inverse um. Width in nm."
    with a.output.open("xb") as out:
        out.write(gzip.compress(json.dumps(view(data),allow_nan=False,separators=(",",":")).encode(),mtime=0))
