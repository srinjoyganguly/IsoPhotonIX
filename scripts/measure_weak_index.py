"""Quadrant Maxwell modes at fixed frequency, all lengths in um."""
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

C=12.075663669334666
B=2.1249983698346497
K=2*np.pi/1.55
PLAN=Path("docs/verification/vector-eme-index-protocol.json")
OLD=PLAN.with_name("vector-eme-matched-third-r32.json")
ROOT=Path("datasets/weak-index")
WIDTH=(.5,.46)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def cases():
    for path,key in json.loads(PLAN.read_bytes())["pins"].items():
        if digest(Path(path))!=key:
            raise ValueError(path)
    for kind in ("yee","fem"):
        yield kind,0,0,0
        for w in WIDTH:
            for size in (12,16):
                for n in ((24,48,72,96) if kind=="yee" else (12,20,28)):
                    yield kind,w,size,n
                if kind=="fem":
                    yield "flip",w,size,28
    for r in (24,32):
        for w in WIDTH:
            for axes in ("raw","y","z","yz"):
                yield axes,w,12,r


def lines(kind,w,size,n):
    if not w:
        return np.linspace(0,.5,25),np.linspace(0,.4,21)
    def axis(key,width):
        if kind in ("raw","y","z","yz"):
            x=np.arange(n*size//2+1)/n
            if key in kind:
                x[round(width*n/2)]=width/2
            return x
        t=np.linspace(0,1,round(n*width/.44)+1)
        yee=kind=="yee"
        x=list(width/2*(1-(1-t)**1.5 if yee else np.sin(np.pi*t/2)))
        while x[-1]<size/2:
            h=(x[-1]-x[-2])*(1.10 if yee else 1.26)
            x.append(min(x[-1]+min(h,.07 if yee else .2),size/2))
        return np.array(x)
    return axis("y",w),axis("z",.22)


def target(w):
    if not w:
        return np.sqrt(C-(1.55/2)**2*(1+1/.8**2))
    return json.loads(OLD.read_bytes())["native_modes"][2+3*WIDTH.index(w)]["native_n"][0]


def mid(x):
    return (x[1:]+x[:-1])/2


def fem(kind,w,y,z):
    from femwell.maxwell.waveguide import compute_modes
    from skfem import MeshTri, Basis, ElementTriP0
    grid=MeshTri.init_tensor(y,z)
    if kind=="flip":
        # Reverse the connectivity while keeping each vertex fixed.
        grid=MeshTri(grid.p,
                     np.arange(len(y)*len(z)).reshape(len(y),-1)[::-1].ravel()[grid.t])
    grid=grid.with_boundaries({"outer":lambda p:(p[0]==y[-1])|(p[1]==z[-1])})
    basis=Basis(grid,ElementTriP0(),intorder=6)
    u,v=grid.p[:,grid.t].mean(axis=1)
    inside=(u<w/2)&(v<.11) if w else np.ones_like(u,bool)
    area=4*basis.dx[inside].sum()
    m=compute_modes(basis,np.where(inside,C,B),1.55,n_guess=target(w),
                    order=2,metallic_boundaries="outer")[0]
    return dict(index=m.n_eff,E=m.E,H=m.H,area=area,flux=m.calculate_power().real,
                points=grid.p,tri=grid.t)


def material(y,z,w):
    def fill(x,width):
        h=np.diff(x)
        return h,np.diff(x.clip(max=width/2))/h if w else np.ones_like(h)
    d,f=fill(y,w)
    h,g=fill(z,.22)
    def dual(x):
        return np.r_[0,mid(x)]
    l,u=fill(dual(y),w)
    t,v=fill(dual(z),.22)
    def normal(s):
        return 1/(s/C+(1-s)/B)-B
    ax,ay,az=np.outer(l,t),np.outer(d,t),np.outer(l,h)
    mx=ax*(B+(C-B)*np.outer(u,v))
    my=ay*(B+np.outer(normal(f),v))
    mz=az*(B+np.outer(u,normal(g)))
    return mx,my,mz,ay,az,4*(d@f)*(h@g)


def yee(w,y,z):
    """Eliminate longitudinal fields with PEC walls and natural centre planes.

    p=(Hz,-Hy), D=transverse gradient, L=transverse curl, M=dual areas,
    T=electric mass. beta E=(K I-D Tx^-1 D^t M/K)p and
    beta M p=(K T-L^t area L/K)E. Use LD=0 before sparse assembly.
    """
    from scipy.sparse import diags,eye,kron,vstack,hstack
    from scipy.sparse.linalg import eigs
    def diff(x):
        n=len(x)-1
        return diags(1/np.diff(x))@diags([-1.,1.],[0,1],shape=(n,n))
    dy=kron(diff(y),eye(len(z)-1))
    dz=kron(eye(len(y)-1),diff(z))
    d,l=vstack((dy,dz)),hstack((-dz,dy))
    a,b,c,g,h,area=material(y,z,w)
    inv=diags(1/np.r_[g.ravel(),h.ravel()])
    mass=diags(np.r_[b.ravel(),c.ravel()])
    rot=l.T@diags(np.outer(np.diff(y),np.diff(z)).ravel())@l
    op=inv@(K*K*mass-rot)-d@diags(1/a.ravel())@d.T@mass
    seed=np.random.default_rng(411).standard_normal(op.shape[0])
    val,v=eigs(op.tocsc(),k=1,sigma=(K*target(w))**2,v0=seed,tol=1e-12)
    beta=np.sqrt(val[0])
    e=v[:,0].real
    p=(K*K*mass-rot)@e/(K*beta.real)
    ex=-(d.T@p)/(K*a.ravel())
    # p already carries dual area. Save full electric vector for curl replay.
    return dict(index=beta/K,E=np.r_[ex,e],H=inv@p,area=area,flux=2*e@p)


def key(case):
    return "-".join(map(str,case))


def record(case,acquire=False):
    kind,w,size,n=case
    stem=ROOT/key(case)
    raw,info=[Path(str(stem)+ext) for ext in (".npz",".json")]
    packages=["numpy","scipy"]
    finite=kind in ("fem","flip")
    if finite:
        packages+=["femwell","scikit-fem"]
    bind=dict(case=list(case),protocol=digest(PLAN),worker=digest(Path(__file__)),
              versions={k:version(k) for k in packages})
    if acquire and not info.exists():
        cores=list(os.sched_getaffinity(0))
        env=dict(CUDA_VISIBLE_DEVICES="",JAX_PLATFORMS="cpu",OPENBLAS_NUM_THREADS="1",
                 OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        if len(cores)!=1 or any(os.getenv(k)!=v for k,v in env.items()):
            raise RuntimeError("Require pinned single-thread CPU")
        if raw.exists():
            raise FileExistsError(raw)
        start=time.monotonic()
        y,z=lines(*case)
        data=fem(kind,w,y,z) if finite else yee(w,y,z)
        with raw.open("xb") as f:
            np.savez_compressed(f,y=y,z=z,**data)
        r=dict(bind,core=cores[0],sha=digest(raw),wall=time.monotonic()-start,
               peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with info.open("x") as f:
            json.dump(r,f,allow_nan=False,sort_keys=True)
    r=json.loads(info.read_bytes())
    if any(r[k]!=v for k,v in bind.items()) or r["sha"]!=digest(raw):
        raise ValueError(info)
    return raw,r,digest(info)


if __name__=="__main__":
    cases_by_key={key(k):k for k in cases()}
    for name in sys.argv[1:]:
        path,row,h=record(cases_by_key[name],True)
        with np.load(path) as raw:
            print(name,raw["index"],row["wall"],row["peak_KiB"],flush=True)
