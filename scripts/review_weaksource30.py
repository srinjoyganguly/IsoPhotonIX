"""Replay a source-resolution crossover and diagnose prior prism mismatch."""
import gzip
import json

import numpy as np

from scripts import cross_weaksource30 as c
from scripts import review_weaksolid30 as v
from scripts.cross_weaksource30 import m,s


def overlap(x,y,w):
    """Power fraction and an explicit flux-orthogonal residual."""
    def p(a,b):
        return np.sum(w*(a[0]*b[3].conj()-a[1]*b[2].conj()))
    u,t=p(x,x).real,p(y,y).real
    if not min(u,t)>0:
        raise ValueError("Non-forward port")
    a=(p(x,y)+p(y,x).conj())/(2*t)
    q=abs(a)**2*t/u
    z=x-a*y
    np.testing.assert_allclose(1-q,p(z,z).real/u,atol=1e-12,rtol=0)
    return q,u,t


def effects(q,ok):
    a,b=np.diff(q,axis=0)[0],np.diff(q,axis=1)[:,0]
    x,y=a.mean(),b.mean()
    np.testing.assert_allclose(x+y,q[1,1]-q[0,0],atol=1e-12,rtol=0)
    dominant=None
    if ok:
        if min(a)>0 and x>=2*abs(y):
            dominant="mesh"
        if min(b)>0 and y>=2*abs(x):
            dominant="MPB"
    return dict(mesh=a.tolist(),MPB=b.tolist(),effects=[x,y],interaction=a[1]-a[0],dominant=dominant)


def source(r,h,w):
    from check_third_meep_source import external,joint
    from measure_vector_step_meep import CLAD,FREQ
    path,key=c.case(r,h,w)
    rec=path/"case.json"
    d=m.read(rec)
    if d["key"]!=key or d["sha"]!=m.sha(path/"raw.npz") or not d["material"]<=1e-6:
        raise ValueError("Acquisition")
    with np.load(path/"raw.npz") as f:
        np.testing.assert_array_equal(f["t"],c.T)
        fields=f["fields"]
    u=np.array([joint(a) for a in fields])
    refs=[[joint(a) for a in external(p,w/1000,c.T)] for p in (m.EME,s.z.REF)]
    z=abs(u.conj()@np.swapaxes(refs,1,2))
    quality=[]
    admitted=[]
    for i,(n,t,g) in enumerate(d["rows"]):
        match=z[:,i,2].min()
        competitor=np.maximum(z[:,1-i,2],z[:,i,:2].max(axis=1))
        margin=min(z[:,i,2]-competitor)
        quality.append([n,match,margin])
        if match>=.95 and margin>=.05 and n>np.sqrt(CLAD) and g>0 and abs(t/FREQ-1)<=1e-5:
            admitted.append(i+1)
    return fields[0],dict(id=m.sha(rec),metrics=quality,admitted=admitted)


def cross():
    q=np.zeros((2,2))
    weights=np.ones(len(c.T))
    weights[[0,-1]]=.5
    wt=np.outer(weights,weights)
    records=[]
    repeat=[]
    for i,r in enumerate(s.R):
        for j,h in enumerate((64,80)):
            fields,rows=zip(*(source(r,h,w) for w in s.W))
            records.extend(rows)
            q[i,j]=overlap(*fields,wt)[0]
            if i==j:
                old=[]
                errors=[]
                for w,row in zip(s.W,rows):
                    path=s.stage(r)/"probes"/f"w{w}-r{r}-span6.0"
                    with np.load(path/"fields.npz") as f:
                        np.testing.assert_array_equal(f["y_um"],c.T)
                        np.testing.assert_array_equal(f["z_um"],c.T)
                        old.append(f["Ey_Ez_Hy_Hz"][0])
                    pair=m.read(path/"receipt.json")["candidates"]
                    errors.extend(abs(a["real_n"]-b[0]) for a,b in zip(pair,row["metrics"],strict=True))
                repeat.append([abs(overlap(*old,wt)[0]-q[i,j]),max(errors)])
    ok=bool(np.max(repeat)<=1e-6 and all(o["admitted"]==[1] for o in records))
    return dict(cases=records,Q=q.tolist(),repeat=repeat,ok=ok,**effects(q,ok))


def factors(r,rows):
    """Post hoc. Factor the raw and calibrated powers without changing any gates."""
    def sample(a,b):
        p=s.stage(r)/s.tag(a,b)/"aperture-5.npz"
        if m.read(p.with_name("receipt.json"))["artifacts"][p.name]!=m.sha(p):
            raise ValueError("Archive")
        with np.load(p) as f:
            return f["fields"][-1],f["weights"],abs(f["native_alpha"][-1,:,0])**2,f["native_net_flux"][-1]
    ports=[sample(w,w) for w in s.W]
    out=[]
    for i,(a,row) in enumerate(zip(s.W,rows)):
        src,w,u,t=ports[i]
        dst,k,b,n=ports[1-i]
        dev,l,_,d=sample(a,960-a)
        np.testing.assert_array_equal(w,k)
        np.testing.assert_array_equal(w,l)
        F,D,B=overlap(dev[-1],dst[-1],w)
        I,A,_=overlap(src[0],src[-1],w)
        N=d[-1]/t[0]
        C=(D/d[-1])/(B/n[-1])
        M=(b[-1]/n[-1])/(u[0]/t[0])
        P=D/A
        np.testing.assert_allclose([N*F*C*M,P*F/I,N],[row["calibrated_modal_T"],abs(complex(*row["Meep_t"]))**2,
            row["native_total_axial_T"]],atol=1e-12,rtol=0)
        out.append([N,F,C,M,P,I])
    q=[overlap(ports[0][0][j],ports[1][0][j],ports[0][1])[0] for j in (0,-1)]
    return dict(straight=q,NFCMPI=out)


if __name__=="__main__":
    c.bind()
    prior=v.study()
    if prior!=json.loads(gzip.decompress(c.OLD.read_bytes())):
        raise ValueError("Prior")
    result=cross()
    result.update(plan=m.sha(c.PLAN),worker=m.sha(c.__file__),review=m.sha(__file__),
                  diagnostic=[factors(r,z) for r,z in zip(s.R,prior["drives"])])
    v.archive(result,m.DOC/"vector-eme-weaksource30.json.gz")
