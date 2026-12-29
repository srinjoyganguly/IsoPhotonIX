"""Independent field replay and conditional far-plane propagation budget."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import measure_weak_index as m

OUT=m.PLAN.with_name("vector-eme-index.json.gz")
FIX=m.PLAN.with_name("vector-eme-index-recovery.json")


def symmetric(x,axis,odd=False):
    v=np.moveaxis(x,axis,0)
    return np.moveaxis(np.concatenate((-v[::-1] if odd else v[:0:-1],v)),0,axis)


def curl(raw,w):
    # Restore the full domain and original longitudinal unknown. Rebuild the
    # vector equation with the separate, fixed-beta three-component operator.
    from scripts.propagate_rail import operator
    y,z=[np.r_[-x[:0:-1],x] for x in (raw["y"],raw["z"])]
    a,b=len(y)-1,len(z)-1
    shape=a//2,b//2
    e=[symmetric(symmetric(v.reshape(shape),0,j==1),1,j==2)
       for j,v in enumerate(np.split(raw["E"],3))]
    vals=np.concatenate([v.ravel() for v in e])
    op,_,vol=operator(y,z,np.ones((a,b)),raw["index"].real/1.55)
    h=op@vals/m.K
    masses=[]
    yc,zc=m.mid(y),m.mid(z)
    for i,(u,v) in enumerate(((yc,zc),(y,zc),(yc,z))):
        def fraction(x,extent):
            return np.diff(np.clip(x,-extent/2,extent/2))/np.diff(x)
        f,g=fraction(u,w)[:,None],fraction(v,.22)
        # Normal faces have harmonic rather than arithmetic permittivity.
        den=1+(m.C/m.B-1)*(1-(f if i==1 else g)) if i else 1
        eps=m.B+(m.C-m.B)*f*g/den if w else m.C
        masses.append((np.outer(np.diff(u),np.diff(v))*eps).ravel())
    weight=np.concatenate(masses)
    residual=op.T@(vol*h)/m.K-weight*vals
    relative=np.linalg.norm(residual/np.sqrt(weight))/np.linalg.norm(vals*np.sqrt(weight))
    hy=h[a*b:a*b+(a-1)*b].reshape(a-1,b)
    hz=h[a*b+(a-1)*b:].reshape(a,b-1)
    p=np.r_[hz[a//2:,b//2-1:].ravel(),-hy[a//2-1:,b//2:].ravel()]
    return ((yc,z[1:-1]),(y[1:-1],zc)),[e[1],e[2],hy,hz],relative,np.linalg.norm(p-raw["H"])/np.linalg.norm(p)


def restore(r,w):
    from scipy.sparse import diags,kron,eye,vstack
    from scipy.sparse.linalg import spsolve
    y,z=r["y"],r["z"]
    def d(x):
        n=len(x)-1
        return diags(1/np.diff(x))@diags([-1.,1.],[0,1],shape=(n,n))
    grad=vstack((kron(d(y),eye(len(z)-1)),kron(eye(len(y)-1),d(z))))
    a,b,c,g,h,_=m.material(y,z,w)
    a=a.ravel()
    f=r["E"].copy()
    e=f[len(a):]
    beta=m.K*r["index"].real
    u=grad.T@diags(np.r_[g.ravel(),h.ravel()])
    x=spsolve(u@grad-diags(m.K**2*a),beta*(u@e))
    f[:len(a)]=x
    charge=beta*a*x+grad.T@(np.r_[b.ravel(),c.ravel()]*e)
    err=np.linalg.norm(charge/np.sqrt(a))/np.linalg.norm(beta*np.sqrt(a)*x)
    return dict(r,E=f),err


def triangles(r,w):
    from skfem import MeshTri,Basis,ElementTriN2,ElementTriP2
    mesh=MeshTri(r["points"],r["tri"])
    basis=Basis(mesh,ElementTriN2()*ElementTriP2(),intorder=6)
    i=np.arange(-50,51)
    grid=np.array(np.meshgrid(np.arange(51)/20,np.arange(51)/20,indexing="ij")).reshape(2,-1)
    ties=grid[0]==w/2
    fields=[]
    for field,axis in (("E",0),("H",1)):
        v,b=basis.split(r[field])[0]
        fun=b.interpolator(v)
        sample=np.hstack([fun(p) for p in np.array_split(grid,12,axis=1)])
        if np.any(ties):
            sample[:,ties]=sum(fun(grid[:,ties]+[[s],[0]]) for s in (-1e-8,1e-8))/2
        for j,p in enumerate(sample):
            value=p.reshape(51,51)[np.ix_(abs(i),abs(i))]
            fields.append(value*(np.sign(i)[:,None] if axis==j else np.sign(i)))
    return fields


def references():
    from scripts.measure_matched_third_eme import signed_samples
    sides=[[],[]]
    for row in json.loads(m.OLD.read_bytes())["native_modes"]:
        b=row["binding"]
        p=Path("datasets/weak-port-window/eme-r32")/f"side{b['side']}-mode{b['mode']}"/"fields.npz"
        if m.digest(p)!=row["arrays_sha256"] or not all(row["gates"].values()):
            raise ValueError(p)
        with np.load(p) as r:
            sides[b["side"]].append(signed_samples(r["E"],r["H"],np.arange(-50,51)/20))
    return list(map(np.array,sides))


def verify(case,r,bases):
    from scipy.interpolate import RegularGridInterpolator
    kind,w,s,n=case
    for k,x in zip(("y","z"),m.lines(*case)):
        np.testing.assert_array_equal(r[k],x)
    index=r["index"].item()
    data=dict(area=abs(r["area"].item()-(w*.22 if w else .8)),flux=r["flux"].item())
    ok=abs(index.imag)<1e-8 and np.sqrt(m.B)<index.real<np.sqrt(m.C) and data["area"]<1e-12 and data["flux"]>0
    fe=kind in ("fem","flip")
    if not fe:
        axes,values,data["curl"],data["H"]=curl(r,w)
        if w and kind=="yee":
            data["first_curl"],data["first_H"]=data["curl"],data["H"]
            fixed,data["divergence"]=restore(r,w)
            axes,values,data["curl"],data["H"]=curl(fixed,w)
            ok=ok and data["divergence"]<=1e-7
        ok=ok and max(data["curl"],data["H"])<=1e-7
    if not w:
        exact=m.target(0) if fe else np.sqrt(m.C-sum((2*n*np.sin(np.pi/(2*n))/size/m.K)**2
                                                      for n,size in ((48,1),(40,.8))))
        data["uniform"]=abs(index-exact)
        return data,ok and data["uniform"]<=(1e-5 if fe else 1e-9)
    if fe:
        values=triangles(r,w)
    else:
        xy=np.stack(np.meshgrid(*([np.arange(-50,51)/20]*2),indexing="ij"),axis=-1)
        values=[RegularGridInterpolator(axes[j],v)(xy) for j,v in zip((0,1,1,0),values)]
    eh=np.reshape(values,(2,-1))
    field=(eh/np.linalg.norm(eh,axis=1)[:,None]).ravel()/np.sqrt(2)
    a,b,c=abs(bases[m.WIDTH.index(w)].conj()@field)
    data.update(overlap=c,margin=c-max(a,b))
    return data,ok and c>=.95 and data["margin"]>=.05


def open_doc(suffix):
    return json.loads(gzip.decompress(m.PLAN.with_name("vector-eme-"+suffix+".json.gz").read_bytes()))


def bound(values,face,delta):
    """Pair both physical sections from the same method, box and mesh."""
    n=np.asarray(values)
    phase=20*m.K*(n[:,:,None]+n[:,None,:])
    diff=np.ptp(phase,axis=0)
    q=np.exp(1j*phase)
    change=np.max(abs(q[:,None]-q),axis=(0,1))
    worst=abs(face)*change+delta
    return dict(diameter=np.ptp(n,axis=0).tolist(),unwrapped=diff.tolist(),
                lower=max(0.,float(np.max(worst)-2*delta)),
                change=change.tolist(),worst=worst.tolist(),within=bool(np.max(worst)<=.02))


def compare(indices):
    step=open_doc("weak-transfer")
    x,y=np.array(step["S125_re_im"])
    ports=json.loads(m.OLD.read_bytes())["native_modes"][2::3]
    old=np.array([[complex(*v[k]) for v in ports] for k in ("original_n","native_n")])
    face=(x+1j*y)*np.exp(-1.25j*m.K*np.add.outer(old[1],old[1]))
    delta=step["mesh"][0]
    levels=defaultdict(dict)
    for (kind,w,size,n),v in indices.items():
        if w:levels[kind,size,n][w]=v
    levels={k:[v[w] for w in m.WIDTH] for k,v in levels.items()}
    coarse={}
    for a in ("raw","y","z","yz"):
        v=np.array([levels[a,12,n] for n in (24,32)])
        d=v[1]-v[0]
        coarse[a]=dict(shifts=d.tolist(),total=d.sum(),**bound(v,face,delta))
        if a=="raw":
            pml=abs(v-old.real)
            poles=abs(v[1]-[r[0] for r in open_doc("weak-poles")["poles"]])
            native=bool(pml.max()<=.0005 and poles.max()<=.00001)
    raw=coarse["raw"]
    reduced=abs(coarse["yz"]["total"])<=.5*abs(raw["total"])
    final=[]
    for (kind,_,n),v in levels.items():
        if (kind=="yee" and n>=72) or (kind in ("fem","flip") and n>=20):
            final.append(v)
    limit=bound(final,face,delta)
    if len(final)!=10:
        raise ValueError("Expected ten mesh and method settings")
    return dict(pml=pml.tolist(),poles=poles.tolist(),native=native,coarse=coarse,
                raw_failure=raw["lower"]>.02,halved=bool(reduced),final=limit,
                propagated=bool(limit["within"] and max(limit["diameter"])<=8e-5))


def review():
    if m.digest(Path(m.__file__))!=json.loads(FIX.read_bytes())["worker"]:
        raise ValueError("Changed solver")
    refs=references()
    rows=[]
    limits=defaultdict(list)
    indices={}
    failed,initial={},{}
    for case in m.cases():
        file,meta,h=m.record(case)
        rows.append((meta,h))
        with np.load(file) as data:
            checks,ok=verify(case,data,refs)
            indices[case]=float(data["index"].real)
        if not ok:
            failed[m.key(case)]=checks
        if "first_curl" in checks:
            initial[m.key(case)]=checks["first_curl"]
        for k,v in checks.items():
            limits[(case[0] if not case[1] else "")+k].append(v)
        print(m.key(case),checks,flush=True)
    score=compare(indices)
    eligible=not failed and score["native"]
    score["propagated"]=eligible and score["propagated"]
    return dict(protocol=m.digest(m.PLAN),recovery=m.digest(FIX),worker=m.digest(Path(m.__file__)),review=m.digest(Path(__file__)),
                acquisition=m.sha256("".join(s for _,s in rows).encode()).hexdigest(),
                versions=next(r["versions"] for r,s in rows if len(r["versions"])==4),
                peak_KiB=max(r["peak_KiB"] for r,s in rows),seconds=sum(r["wall"] for r,s in rows),
                indices={m.key(k):v for k,v in indices.items()},failed=failed,
                limits={k:[min(v),max(v)] for k,v in limits.items()},**score,
                first_curl=initial,controls=eligible,qualified=False)


if __name__=="__main__":
    data=json.dumps(review(),allow_nan=False,separators=(",",":")).encode()
    print(data.decode())
    if OUT.exists():
        if gzip.decompress(OUT.read_bytes())!=data:
            raise ValueError("Different result")
    else:
        with OUT.open("xb") as f:
            f.write(gzip.compress(data,mtime=0))
