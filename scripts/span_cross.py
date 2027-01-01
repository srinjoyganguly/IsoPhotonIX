"""Test reciprocity in two overlapping beams and their unit flux combinations."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts.fields_span01 import load, require, sha, v

PLAN = v.DOC / "span-cross.md"
SOURCE = v.DOC / "span01-result.json.gz"


def matrices(inc, scattered, area):
    # Integrate without conjugation. Each beam occupies one row of each input.
    def f(a,b):
        return ((a[:,0]*area).reshape(2,-1) @ b[:,4].reshape(2,-1).T
                - (a[:,1]*area).reshape(2,-1) @ b[:,3].reshape(2,-1).T)

    def gram(fields):
        p = f(fields,fields.conj()).T
        return (p+p.conj().T)/4
    return -gram(inc), (f(inc,scattered)-f(scattered,inc).T)/4, gram(scattered)


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-8,equal_nan=False)


def projected(g,r,h,b):
    """Whiten incident flux. Reciprocity uses transpose on return, not adjoint."""
    require(np.isfinite([g,r,h]).all() and np.isfinite(b).all(), "invalid field")
    w,u=np.linalg.eigh(g)
    require(w[0]>0 and w[-1]/w[0]<=1.e6, "dependent beams")
    q=np.linalg.solve(np.linalg.cholesky(g).conj().T,np.eye(2))
    def stats(x):
        close(x.conj().T@g@x,np.eye(2))
        m=x.T@r@x
        col=np.vstack((m,b@x))
        total=x.conj().T@(h+np.outer(b.conj(),b))@x
        a,c=abs(r[0,1]-r[1,0]),abs(m[0,1]-m[1,0])
        return np.r_[a,c,np.linalg.svd(col,compute_uv=False)**2,np.linalg.eigvalsh(total)]
    values=stats(q)
    close(stats((u/np.sqrt(w))@u.conj().T),values)
    return q,values


def assess(inc,scattered,area,b,diagonal):
    require(all(np.isfinite(a).all() for a in (inc,scattered,area,b,diagonal)), "nonfinite input")
    g,r,h=matrices(inc,scattered,area)
    close(g.diagonal(),np.ones(2))
    close(r.diagonal(),diagonal)
    q,values=projected(g,r,h,b)
    for x in (q,np.diag(np.exp(1j*np.array([.31,-1.2])))[:,::-1]):
        fields=[np.tensordot(x.T,z,axes=1) for z in (inc,scattered)]
        G,R,H=matrices(*fields,area)
        close(G,x.conj().T@g@x)
        close(R,x.T@r@x)
        close(H,x.conj().T@h@x)
        _,observed=projected(G,R,H,b@x)
        # A general basis change preserves the orthogonalised defect only.
        close(observed[1:],values[1:])
        if x is not q:
            close(observed[0],values[0])
    raw,orth,peak=values[:3]
    def parts(z):
        return np.stack((z.real,z.imag),axis=-1).tolist()
    return dict(G=parts(g),R=parts(r),H=parts(h),guide=parts(b),
                condition=float(np.linalg.cond(g)),raw=float(raw),orthogonal=float(orth),
                collected=values[2:4].tolist(),signed=values[4:].tolist(),
                passed=[bool(raw<=.005),bool(orth<=.005),bool(peak<=1.000001)])


def review(root):
    plan=sha(PLAN)
    require(plan=="83ae5afd34c0acc7a8e20c4125cd116410b64481e4c0090d5db7534bc0183af8","plan")
    doc=v.read(SOURCE,"e75aa93ca3e2add6e4c91f503f276fd9a8738dfed574e99698f63992319407ef")
    arms=("fixed","wide")
    blocks=[]
    for name in arms:
        folder=root/"span01-native"/("span-"+name)
        require(sha(folder/"spectrum.json")==doc[name]["spectrum"],"beam")
        frame,_=load(folder)
        if blocks:
            for k in v.AXES:
                np.testing.assert_array_equal(frame[k],blocks[0][k])
        blocks.append(frame)
    area=v.area(*(frame[k] for k in v.AXES[:2]))
    out=[]
    for i in range(5):
        inc,scattered,b,diagonal=[],[],[],[]
        for name,data in zip(arms,blocks):
            anchor=doc[name]["anchor"]
            run=doc[name]["full"]
            def z(key):
                pair=run["spectrum"][key]
                return complex(pair["real"][i],pair["imag"][i])
            gauge=complex(anchor["gauge_real"][i],anchor["gauge_imag"][i])
            scale=np.sqrt(run["incident_power"][i])*gauge
            inc.append(data["reference"][i]/scale)
            scattered.append((data["device"][i]-data["reference"][i])/scale)
            b.append(z("s21"))
            diagonal.append(z("s11"))
        out.append(assess(np.stack(inc),np.stack(scattered),area,np.array(b),diagonal))
    return dict(plan=plan,source=sha(SOURCE),code=sha(__file__),waves_um=doc["wavelength_um"],cases=out)


if __name__=="__main__":
    result=review(Path(sys.argv[1]))
    payload=json.dumps(result,separators=(",",":"),allow_nan=False).encode()
    with Path(sys.argv[2]).open("xb") as f:
        f.write(gzip.compress(payload,mtime=0))
