"""Block Krylov solution for an abrupt, exterior-loaded Maxwell junction."""
from importlib.util import module_from_spec
import os
import resource
import time

import numpy as np
from numpy.linalg import norm

from scripts import measure_weak30 as m
from scripts import check_weak_admittance as w


def port(r):
    d=m.read(m.MATCH)
    if r==24:
        p=m.EME/"arrays.npz"
        if m.sha(p)!=d["original_matrix_sha256"]:
            raise ValueError("Changed reference")
        with np.load(p) as f:
            return np.array([f[k][:,:,1:].reshape(6,-1) for k in "EH"]),f["beta"].ravel()[2::3]
    if r!=32:
        raise ValueError("Unknown resolution")
    u,b=[],[]
    for row in d["native_modes"]:
        cfg=row["binding"]
        p=w.RAW/f"side{cfg['side']}-mode{cfg['mode']}"/"fields.npz"
        if m.sha(p)!=row["arrays_sha256"] or not all(row["gates"].values()):
            raise ValueError("Changed reference")
        with np.load(p) as f:
            u.append(np.array([f[k][1:].ravel() for k in "EH"])*complex(*row["phase_gauge"]))
            b.append(f["beta"].item())
    return np.stack(u,axis=1),np.array(b[2::3])


def restricted(r):
    from scipy.sparse import vstack
    model=module_from_spec(w.__spec__)
    model.__loader__.exec_module(model)
    model.R,model.N=r,6*r
    matrices=[]
    for width in (.5,.46):
        q,a,b=model.blocks(width)
        j=(6*r)**2
        p=vstack([q[j:],q[:j]]).tocsr()
        matrices.append((a@p,p.T@b))
    return matrices,q,p


def root(c,u,n):
    from scipy.sparse import eye
    from scipy.sparse.linalg import splu
    x,b=np.polynomial.legendre.leggauss(n)
    t=8*(1+x)/(1-x)
    out=np.zeros_like(u,dtype=complex)
    j=eye(len(u),format="csc")
    for y,z in zip(t,b/(1-x)**2):
        out+=z*splu(y*y*j-1j*c,permc_spec="MMD_AT_PLUS_A").solve(u)
    return out*(32/np.pi*np.exp(-.25j*np.pi))


def projecting(matrices,scale):
    ab=[(a,b,(a@b).tocsc()) for a,b in matrices]
    def apply(x,n=48):
        e,h=np.vsplit(x,2)
        for s,(a,b,c) in zip((-1,1),ab):
            f=root if n==48 else w.root
            # R=(AB)^(-1/2). Y=B R, Z=R A. Project using scaled magnetic units.
            u,v=np.hsplit(f(c,np.hstack([e,a@h]),n),2)
            yield (x+s*np.vstack([v/scale,scale*(b@u)]))/2
    return apply


def relative(v,ref):
    return float(max(norm(v,axis=0)/norm(ref,axis=0)))


def solve(d,apply,checkpoint=None):
    basis=[]
    images=[[],[]]
    residuals=[]
    v=d
    for j in range(20):
        if j:
            for _ in range(2):
                v=v-V@(V.conj().T@v)
        block=np.linalg.qr(v)[0]
        basis.append(block)
        V=np.hstack(basis)
        if checkpoint:
            vals=checkpoint(j,block,apply)
        else:
            vals=list(apply(block))
        for side,val in zip(images,vals,strict=True):
            side.append(val)
        a,b=map(np.hstack,images)
        v=a[:,-2:]+b[:,-2:]
        y,_,rank,_=np.linalg.lstsq(a+b,d,rcond=1e-12)
        if rank!=V.shape[1]:
            raise ValueError("Dependent Krylov space")
        residuals.append(relative((a+b)@y-d,d))
        print(j+1,residuals[-1],flush=True)
        if residuals[-1]<1e-8:
            break
    z=V@y
    left,right=apply(z,96)
    check=max(relative(left-a@y,d),relative(right-b@y,d))
    return left,-right,residuals,relative(left+right-d,d),check


def analyse(matrices,q,p,r,modes,beta,checkpoint=None):
    l=np.linalg.norm(modes,axis=(1,2))
    scale=l[0]/l[1]
    e,h=[a[2::3].T for a in modes]
    u,v=q.T@e,p.T@h
    parity=max(relative(q@u-e,e),relative(p@v-h,h))
    if parity>1e-7:
        raise ValueError("Native parity")
    for i,(a,b) in enumerate(matrices):
        if max(norm(a@v[:,i]/beta[i]-u[:,i])/norm(u[:,i]),
               norm(b@u[:,i]/beta[i]-v[:,i])/norm(v[:,i]))>1e-7:
            raise ValueError("Native eigenpair")
    d=np.vstack([u*[-1,1],-v*scale])
    left,right,residuals,err,test=solve(d,projecting(matrices,scale),checkpoint)
    n=np.arange(6*r)/r-3
    s,t=[1+3j*np.maximum(2*abs(z)-5,0)**3 for z in (n,n+.5/r)]
    measure=np.r_[np.outer(t,s).ravel(),-np.outer(s,t).ravel()]
    signs=np.repeat([1,-1],len(measure)//2)
    def swap(x):
        return np.vstack(np.vsplit(x,2)[::-1])
    weights=np.sum(measure[:,None]*e*swap(h),axis=0)
    S=[]
    checks=[]
    total=0
    for i,field in enumerate([left,right]):
        x,y=np.vsplit(field,2)
        x,y=q@x,p@y*((2*i-1)/scale)
        total+=np.real((signs[:,None]*x*swap(y.conj())).sum(axis=0))/(2*r*r)
        a=(measure*swap(h)[:,i])@x/weights[i]
        b=(measure*e[:,i])@swap(y)/weights[i]
        checks.append(float(max(abs(a-b))))
        S.append(a)
    S=np.array(S)
    cs=weights*S[(0,1),(1,0)]
    asym=abs(cs[0]-cs[1])/max(abs(cs))
    ok=(err<=1e-5 and test<=1e-6 and max(checks)<=1e-7 and max(total)<=1.02 and asym<=.02)
    return dict(face=[S.real.tolist(),S.imag.tolist()],beta=[beta.real.tolist(),beta.imag.tolist()],
                parity=parity,residuals=residuals,residual=err,replay=test,project=checks,
                flux=total.tolist(),reciprocity=asym,passed=bool(ok))


def acquire(r):
    import scipy
    if len(os.sched_getaffinity(0))!=1 or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("Use one CPU thread")
    folder=m.ROOT/f"krylov-{r}"
    folder.mkdir(exist_ok=True)
    key=dict(plan=m.identity(500),r=r,worker=m.sha(__file__),numpy=np.__version__,scipy=scipy.__version__)
    def step(j,x,apply):
        p=folder/f"{j}.npz"
        record=folder/f"{j}.json"
        if not record.exists():
            start=time.monotonic()
            left,right=apply(x)
            with p.open("xb") as f:
                np.savez(f,x=x,left=left,right=right)
            m.save(record,dict(key=key,fields=m.sha(p),seconds=time.monotonic()-start))
            return left,right
        old=m.read(record)
        if old["key"]!=key or m.sha(p)!=old["fields"]:
            raise ValueError("Changed solve")
        with np.load(p) as data:
            np.testing.assert_array_equal(data["x"],x)
            return data["left"],data["right"]
    out=analyse(*restricted(r),r,*port(r),step)
    print(out,flush=True)
    m.save(folder/"result.json",dict(**key,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**out))


if __name__=="__main__":
    import sys
    acquire(int(sys.argv[1]))
