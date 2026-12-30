"""Conforming Maxwell step with one transverse discretisation on both sides."""
import os
import resource
import sys
import time

import numpy as np
from numpy.linalg import norm

from scripts import measure_weak_index as g
from scripts import review_weak_index as r
from scripts import solve_weak30 as k
from scripts.solve_weak30 import m

PLAN=m.DOC/"vector-eme-weakgrid30-protocol.json"


def axes(n):
    def line(end):
        x=list(end*(1-(1-np.linspace(0,1,round(n*end/.22)+1))**1.5))
        if end==.23:
            x.extend(.24-.01*np.cos(np.linspace(0,np.pi,round(n*.03/.22)+1)[1:]))
            x[-1]=.25
        while x[-1]<8:
            h=min(.09,1.11*(x[-1]-x[-2]))
            x.append(8 if x[-1]+1.4*h>=8 else x[-1]+h)
        return np.array(x)
    return line(.23),line(.11)


def blocks(y,z,w,pml=True):
    from scipy.sparse import diags,eye,kron,vstack,hstack,block_diag
    def steps(x):
        if pml:
            x=x+3j/32*np.maximum(0,x-6)**4
        h=np.diff(x)
        i=diags(1/h)@diags([-1.,1.],[0,1],shape=(len(h),len(h)))
        return i,h,np.diff(np.r_[0,g.mid(x)])
    u,h,a=steps(y)
    v,t,b=steps(z)
    dy,dz=kron(u,eye(len(t))),kron(eye(len(h)),v)
    d,l=vstack((dy,dz)).tocsr(),hstack((-dz,dy))
    mx,my,mz,ay,az,area=g.material(y,z,w)
    real=np.r_[ay.ravel(),az.ravel()]
    X=np.outer(a,b).ravel()
    M=np.r_[np.outer(h,b).ravel(),np.outer(a,t).ravel()]
    def dual(x):
        return np.diff(np.r_[0,g.mid(x)])
    R=np.outer(dual(y),dual(z)).ravel()
    ex=mx.ravel()/R
    et=np.r_[my.ravel(),mz.ravel()]/real
    for eps in (ex,et):
        for value in (g.B,g.C):
            eps[abs(eps-value)<1e-13]=value
    rot=l.T@diags(np.outer(h,t).ravel())@l
    J=eye(len(M))
    K=g.K
    A=K*J-d@diags(1/(K*X*ex))@d.T@diags(M)
    B=K*diags(et)-diags(1/(K*M))@rot
    # LD=0 eliminates the fourth derivative. Uniform-material mixed
    # derivatives cancel exactly. Assemble just their interface jump.
    lap=(diags(1/M)@rot+d@diags(1/X)@d.T@diags(M)).tocsr()
    j=len(X)
    lap=block_diag((lap[:j,:j],lap[j:,j:]))
    jump=d.tocoo(copy=True)
    jump.data*=et[jump.row]/ex[jump.col]-1
    jump.eliminate_zeros()
    C=K*K*diags(et)-lap-d@diags(1/X)@jump.T@diags(M)
    scale=np.sqrt(real)
    def longitudinal(p):
        return (d.T@(M*p/scale))/(K*X*ex)*np.sqrt(R)
    abc=[(diags(scale)@f@diags(1/scale)).tocsc() for f in (A,B,C)]
    return abc,scale,M/real,longitudinal,area


def eigen(C,target):
    from scipy.sparse.linalg import eigs
    v=np.random.default_rng(411).standard_normal(C.shape[0])
    val,x=eigs(C,k=1,sigma=(g.K*target)**2,v0=v,tol=1e-12)
    return np.sqrt(val[0]),x[:,0]


def guide(y,z,w,ref):
    from scipy.sparse import eye
    from scipy.sparse.linalg import splu
    from scipy.interpolate import RegularGridInterpolator
    ref0=g.yee(w,y,z)["index"]
    def lossless():
        return eigen(blocks(y,z,w,False)[0][2],g.target(w))[0]/g.K
    check=abs(lossless()-ref0)
    abc,scale,W,ex,area=blocks(y,z,w)
    a,b,c=abc
    beta,e=eigen(c,g.target(w))
    # p^T W is the dual electric eigenvector. Inverse iteration avoids
    # amplifying short-scale roundoff by differentiating twice more.
    seed=b@e/beta
    lu=splu(c.T.tocsc()-beta**2*(1+1e-7j)*eye(len(e),format="csc"))
    v=W*seed
    for _ in range(3):
        v=lu.solve(v)
        v/=norm(v)
    p=v/W
    p*=np.vdot(p,seed)/np.vdot(p,p)
    errs=[norm(c@e/beta**2-e)/norm(e),norm(seed-p)/norm(p),norm(a@p/beta-e)/norm(e)]
    def mask(a,b):
        return ((a[:,None]>=6)|(b>=6)).ravel()
    intensity=abs(np.r_[ex(p),e])**2
    use=np.r_[mask(y[:-1],z[:-1]),mask(g.mid(y),z[:-1]),mask(y[:-1],g.mid(z))]
    tail=intensity[use].sum()/intensity.sum()
    def samples(f,i):
        t=np.arange(-50,51)/20
        s=(g.mid(y),z[:-1]) if i==0 else (y[:-1],g.mid(z))
        v=RegularGridInterpolator(s,f.reshape(len(y)-1,-1),bounds_error=False,fill_value=0)
        return v(tuple(np.meshgrid(abs(t),abs(t),indexing="ij")))*np.sign(t).reshape((-1,1) if i==0 else (1,-1))
    u,v,h,j=[samples(x,i%2) for i,x in enumerate(np.split(np.r_[e/scale,p/scale],4))]
    values=np.reshape([u,v,-j,h],(2,-1))
    scores=ref.conj()@(values/norm(values,axis=1)[:,None]).ravel()/np.sqrt(2)
    ov=abs(scores[2])
    margin=ov-max(abs(scores[:2]))
    gauge=np.exp(-1j*np.angle(scores[2]))/np.sqrt(2*np.vdot(p,e).real)
    e,p=e*gauge,p*gauge
    flux=2*np.vdot(p,e).real
    ok=check<=1e-9 and abs(flux-1)<1e-12 and max(errs)<=1e-7 and abs(area-w*.22)<=1e-12
    ok=ok and tail<=.005 and -20*beta.imag<=1e-5 and ov>=.95 and margin>=.05
    return abc,e,p,beta,W,dict(index=ref0.real,lossless=check,area=area,eigen=errs,overlap=ov,margin=margin,
              flux=flux,pml=tail,passed=bool(ok))


def rule(n):
    x,w=np.polynomial.legendre.leggauss(n)
    t=(36 if n==96 else 48)*((1+x)/(1-x))**2
    return t,2/np.pi*np.sqrt(-1j)*4*w*t/(1-x*x)


def controls():
    beta=np.geomspace(.3,10000,501)
    beta=np.r_[beta,1j*beta]
    errors=[]
    for n in (96,144):
        t,w=rule(n)
        errors.append(max(abs(beta*(w@(1/(t[:,None]**2-1j*beta**2)))-1)))
    y,z=g.lines("yee",0,0,0)
    ix=eigen(blocks(y,z,0,False)[0][2],g.target(0))[0]/g.K
    exact=np.sqrt(g.C-sum((2*n*np.sin(np.pi/(2*n))/size/g.K)**2 for n,size in ((48,1),(40,.8))))
    return [abs(ix-exact),*errors]


def advance(folder,key):
    from scipy.sparse import eye
    from scipy.sparse.linalg import splu
    import hashlib
    def root(side,c,u,n):
        tag=dict(key=key,source=hashlib.sha256(u.tobytes()).hexdigest(),side=side,n=n)
        stem=folder/f"partial-{side}"
        out=np.zeros_like(u,dtype=complex)
        start=0
        stamp=stem.with_suffix(".json")
        raw=stem.with_suffix(".npz")
        if stamp.exists() and m.read(stamp)["tag"]==tag:
            if m.sha(raw)!=m.read(stamp)["sha"]:
                raise ValueError("Broken partial")
            with np.load(raw) as f:
                start=int(f["i"])
                out=f["sum"]
        j=eye(c.shape[0],format="csc")
        for i,(y,z) in enumerate(zip(*rule(n))):
            if i<start:
                continue
            out+=z*splu(y*y*j-1j*c,permc_spec="MMD_AT_PLUS_A").solve(u)
            if (i+1)%24==0:
                temp=stem.with_suffix(".next.npz")
                np.savez(temp,i=i+1,sum=out)
                marker=stem.with_suffix(".next.json")
                m.save(marker,dict(tag=tag,sha=m.sha(temp)))
                temp.replace(raw)
                marker.replace(stamp)
                print(side,i+1,n,time.monotonic(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return out

    def block(i,x,apply):
        marker=folder/f"{i}.json"
        data=folder/f"{i}.npz"
        if marker.exists():
            prev=m.read(marker)
            if prev["key"]!=key or m.sha(data)!=prev["sha"]:
                raise ValueError("Changed iteration")
            with np.load(data) as f:
                np.testing.assert_array_equal(f["x"],x)
                return f["left"],f["right"]
        left,right=apply(x)
        with data.open("xb") as f:
            np.savez(f,x=x,left=left,right=right)
        m.save(marker,dict(key=key,sha=m.sha(data)))
        return left,right
    return root,block


def run(n,ports_only=False):
    import scipy
    for p,h in m.read(PLAN)["pins"].items():
        if m.sha(p)!=h:
            raise ValueError(p)
    if n not in (48,72) or len(os.sched_getaffinity(0))!=1 or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("Require registered mesh and one CPU")
    key=dict(n=n,parent=m.identity(500),protocol=m.sha(PLAN),worker=m.sha(__file__),
             numpy=np.__version__,scipy=scipy.__version__)
    folder=m.ROOT/f"grid-{n}"
    folder.mkdir(exist_ok=True)
    y,z=axes(n)
    ab,e,h,beta,wt,checks=zip(*(guide(y,z,w,ref) for w,ref in zip(g.WIDTH,r.references())))
    np.testing.assert_array_equal(*wt)
    W=wt[0]
    beta=np.array(beta)
    e,h=np.stack(e,axis=1),np.stack(h,axis=1)
    stage=dict(**key,checks=checks,controls=controls(),shape=[len(y)-1,len(z)-1],
               beta=[beta.real.tolist(),beta.imag.tolist()])
    print(stage)
    raw=folder/"modes.npz"
    bind=folder/"ports.json"
    if not bind.exists():
        with raw.open("xb") as f:
            np.savez(f,e=e,h=h,y=y,z=z,W=W)
        m.save(bind,dict(**stage,data=m.sha(raw)))
    if m.read(bind)["data"]!=m.sha(raw) or m.read(bind)["worker"]!=key["worker"]:
        raise ValueError("Changed modes")
    with np.load(raw) as f:
        for name,v in zip("ehyzW",(e,h,y,z,W)):
            np.testing.assert_array_equal(f[name],v)
    if not all(o["passed"] for o in checks) or not np.all(np.array(stage["controls"])<=[1e-9,1e-7,1e-7]):
        raise ValueError("Failed guide controls")
    if ports_only:
        return
    scale=norm(e)/norm(h)
    root,save=advance(folder,key)
    def project(x,nodes=48):
        u,v=np.vsplit(x,2)
        for s,(a,b,c) in zip((-1,1),ab):
            f,g=np.hsplit(root(s,c,np.hstack([u,a@v]),96 if nodes==48 else 144),2)
            yield (x+s*np.vstack([g/scale,scale*(b@f)]))/2
    d=np.vstack([e*[-1,1],-scale*h])
    left,right,seq,err,replay=k.solve(d,project,save)
    weights=np.sum(W[:,None]*e*h,axis=0)
    S=[]
    proj=[]
    flux=0
    for i,field in enumerate((left,right)):
        u,v=np.vsplit(field,2)
        v=v*((2*i-1)/scale)
        a=(W*h[:,i])@u/weights[i]
        b=(W*e[:,i])@v/weights[i]
        proj.append(max(abs(a-b)))
        S.append(a)
        flux+=2*np.sum(u*v.conj(),axis=0).real
    S=np.array(S)
    a=weights*S[(0,1),(1,0)]
    asym=abs(a[0]-a[1])/max(abs(a))
    ok=err<=1e-5 and replay<=1e-6 and max(proj)<=1e-7 and max(flux)<=1.02 and asym<=.02
    fields=folder/"traces.npz"
    with fields.open("xb") as f:
        np.savez(f,left=left,right=right,d=d)
    out=dict(port=m.sha(bind),fields=m.sha(fields),face=[S.real.tolist(),S.imag.tolist()],flux=flux.tolist(),
             residual=err,replay=replay,reciprocity=asym,project=proj,residuals=seq,passed=bool(ok),
             peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    m.save(folder/"result.json",out)
    print(out)


if __name__=="__main__":
    run(int(sys.argv[1]),sys.argv[2:]==["--ports"])
