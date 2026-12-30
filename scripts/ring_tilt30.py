"""Withheld arctan(1/2) rail. Same units and material as ring_oblique30."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from scripts import ring_oblique30 as o
from scripts.ring_oblique30 import SI, OX, check, sp

S=np.sqrt(5)
X,Y=-1/S,2/S
P=[(2*j-i,2*i+j) for i,j in o.OFFSETS]


def material(r,c,z,d):
    n,m=np.ceil([S*r*c,r*c]).astype(int)
    a=3.1*S*r-.5+d
    u=np.arange(-n,n)-a+round(a)
    def cdf(v):
        # Difference of two uniform coordinates of widths 2 and 1.
        v=v.clip(-1.5,1.5)
        return sum(sign*np.maximum(v+t,0)**2 for t,sign in
                   ((1.5,1),(.5,-1),(-.5,-1),(-1.5,1)))/4
    def fill(p):
        w=.2*r*S
        q=cdf(w-p)-cdf(-w-p)
        return np.where(q<1e-10,0,np.where(q>1-1e-10,1,q))
    f,g,h=[fill(u+b) for b in (-.5,1,0)]
    def mix(b):
        edges=np.arange(-m,m+1)-z-.5+b
        return np.diff(edges.clip(-.09*r,.09*r)),np.diff(np.minimum(edges,-.09*r))
    s,b=mix(.5)
    ez=h[:,None]/(s/SI+b/OX+1-s-b)+(1-h[:,None])/(b/OX+1-b)
    s,b=mix(0)
    def static(v):
        t=b*OX+1-s-b+s*(1+v[:,None]*(SI-1))
        w=1/(b*OX+1-s-b+s/(1+v[:,None]*(1/SI-1)))
        return t,w,w-1/t
    e,i,q=static(f)
    v,l,h=static(g)
    A,B=1/e+q*X**2,1/v+h*Y**2
    L=np.zeros((4,*A.shape))
    err=0.
    for k in np.where(s>1e-12)[0]:
        j=np.arange(2*n)
        idx=(j+np.array([p for p,t in P])[:,None])%(2*n)
        x,y=A[:,k],B[:,k]
        cap=np.sqrt(np.maximum(0,np.minimum((x-1/SI)*(y[idx]-1/SI),(1-x)*(1-y[idx]))))/4
        old=np.clip(X*Y*(q[:,k]+h[idx,k])/8,-cap,cap)
        wall=lambda w:(w>1e-10)&(w<1-1e-10)
        mask=(cap>1e-12)&(wall(f)|wall(g[idx]))
        I,J=j[np.where(mask)[1]],idx[mask]
        t=cap[mask]
        mat=np.zeros((4,2*n,len(I)))
        col=np.arange(len(I))
        mat[0,I,col]=Y*t
        mat[1,I,col]=X*t*v[J,k]
        mat[2,J,col]=X*t
        mat[3,J,col]=-Y*t*e[I,k]
        H=np.vstack((*mat,1e-5*np.eye(len(I))))
        rhs=np.r_[X*(i[:,k]-x),Y*(x*e[:,k]-1),Y*(l[:,k]-y),X*(1-y*v[:,k]),1e-5*old[mask]/t]
        sol=o.lsq_linear(H,rhs,bounds=(-1,1),method="bvls",tol=1e-14)
        hscale=np.linalg.norm(H,axis=0)
        a=sol.x*hscale
        err=max(err,max(abs(a-(a-H.T@sol.fun/hscale).clip(-hscale,hscale))))
        L[:,:,k][mask]=t*sol.x
        check(sol.success and err<=2e-6 and np.min(16*(cap**2-L[:,:,k]**2))>=-2e-7,"links")
    return np.array([A,B,1/ez]),L,err

def operators(r,beta,D,L,audit=False):
    _,u,v=D.shape
    I=sp.eye(u*v,format="csr")
    row=np.arange(u*v).reshape(u,v)
    def shift(p,k=0):
        return I[np.roll(row,(-p,-k),axis=(0,1)).ravel()]
    t=np.exp(1j*beta/(S*r))
    x=r*(t**2*shift(-1)-I)
    y=r*(t*shift(2)-I)
    z=r*(shift(0,1)-I)
    C=sp.bmat([[None,-z,y],[z,None,-x],[-y,x,None]],format="csr")
    a,b,c=map(lambda h:sp.diags(h.ravel()),D)
    K=sum(t**s*sp.diags(l.ravel())@shift(p) for (p,s),l in zip(P,L))
    M=sp.bmat([[a,K,None],[K.getH(),b,None],[None,None,c]],format="csr")
    if audit:
        p,k=np.indices((u,v))
        h=np.exp(2j*np.pi*(p/u+k/v))
        d=r*(np.array([t*t/h[1,0],t*h[2,0],h[0,1]])-1)
        w=(np.array([d[1],-d[0],0])[:,None,None]*h).ravel()
        check(np.linalg.norm(C@(C.getH()@w)/np.vdot(d,d)-w)<1e-10*np.linalg.norm(w),"plane")
        f=np.random.default_rng(733).normal(size=D.shape)
        g=f*D+0j
        for (i,j),l in zip(o.OFFSETS,L):
            m=(p+2*j-i)%u
            g[0]+=l*f[1,m,k]*t**(2*i+j)
            g[1,m,k]+=l*f[0]/t**(2*i+j)
        check(np.linalg.norm(M@f.ravel()-g.ravel())<1e-10*np.linalg.norm(g),"stencil")
    return C,M,t


def solve(r,c,z,d,k0,dt,bracket=None):
    D,L,e=material(r,c,z,d)
    target=(2*np.sin(k0*dt/2)/dt)**2
    b=1.93*k0
    prev=None
    steps=[]
    for it in range(7):
        if bracket:
            if it==2:
                return steps
            b=k0*(bracket+(-1)**it*1e-6)
        C,M,t=operators(r,b,D,L,it==0)
        A=M@C.getH()@C if bracket else C@M@C.getH()
        if not bracket:
            check(abs(A-A.getH()).max()<=1e-10,"Hermitian")
        sigma=target*(.995 if bracket else .975)
        lu=o.splu((A-sigma*sp.eye(D.size)).tocsc(),permc_spec="MMD_AT_PLUS_A")
        op=o.LinearOperator(A.shape,matvec=lu.solve,dtype=A.dtype)
        fn=sp.linalg.eigs if bracket else o.eigsh
        w,h=fn(A,1 if bracket else 3,sigma=sigma,OPinv=op,ncv=14,tol=1e-10,
               v0=np.random.default_rng(97).normal(size=D.size))
        del op,lu
        if bracket:
            check((w[0].real-target)*(-1)**it>0 and np.linalg.norm(A@h[:,0]-target*h[:,0])<1e-5,"bracket")
            steps.append(w[0].real-target)
            continue
        x,y,v=(M@(C.getH()@h)).reshape((*D.shape,3))
        norm=lambda f:np.sum(abs(f)**2,axis=(0,1))
        a=norm(((np.roll(y,1,0)+np.roll(y,2,0))*np.sqrt(t)-x)/S)
        te=a/(a+norm(v))
        i,=np.flatnonzero((te>.65)&(w>0)&(w<(2*r*np.sin(b/(2*r)))**2/OX))
        ev,f=w[i],h[:,i]
        def ray(q):
            C,M,_=operators(r,b+q,D,L)
            g=C.getH()@f
            return np.vdot(g,M@g).real
        slope=(ray(.0001)-ray(-.0001))/.0002
        overlap=1. if prev is None else abs(np.vdot(prev,f))
        err=np.linalg.norm(A@f-ev*f)/ev
        check(slope>0 and b/k0>1.4441 and overlap>.95 and err<=1e-8,"mode")
        steps.append([b/k0,te[i],overlap,slope,err,ev/target-1])
        print(steps[-1],flush=True)
        if abs(ev/target-1)<=1e-8:
            return dict(index=b/k0,steps=steps,gradient=e)
        b-=(ev-target)/slope
        prev=f
    raise ValueError("root")

def run(data,home,mode):
    source=o.EV/"ring-oblique30.json.gz"
    check(o.digest(source)=="31cf8203740d35a089fb2316f89b4beb8edf42c247b2e30f5a26cb1c63ff66b2","guide")
    forecast={}
    for r,m in json.loads(gzip.decompress(source.read_bytes())).items():
        n=-np.diff(m["index"],axis=-1)[:,:,0]
        forecast[r]=(.36*n[0]+.64*n[1:]).tolist()
    f=home/"prediction.json"
    if mode=="predict":
        with f.open("x") as out:
            json.dump(forecast,out)
        return
    check(json.loads(f.read_bytes())==forecast,"prediction")
    result={}
    for r in (24,28):
        grid=np.empty((2,2,2))
        for i,j,h in np.ndindex(grid.shape):
            c,d,z=(1.45,1.65)[j],i/2,h/2
            path=home/f"{r}-{i}{j}{h}.json"
            if mode!="review" and mode!=path.stem:
                continue
            _,pins,dt,p=o.setup(data,r,z)
            k=2*np.pi/p["lambda_um"]
            pins.update(code=o.digest(__file__),forecast=o.digest(f),trial=path.stem)
            if mode!="review":
                answer=solve(r,c,z,d,k,dt)
                with path.open("x") as out:
                    json.dump(dict(inputs=pins,output=answer),out,allow_nan=False)
                return
            record=json.loads(path.read_bytes())
            check(record["inputs"]==pins,"case")
            grid[i,j,h]=record["output"]["index"]
        if mode!="review":
            continue
        dn=grid[:,:,0]-grid[:,:,1]
        error=abs(np.array(forecast[str(r)])[:,None]-dn)
        scale=1000*p["peaks_um"][1]/np.array(p["group_indices"])
        motion=dn[:,:,None]*scale
        result[r]=dict(delta=dn.tolist(),controls=bool(np.max(np.ptp(dn,axis=1))<=.0008),
            bracket=solve(r,1.45,0,0,k,dt,grid[0,0,0]),error=error.tolist(),
            index_pass=int((error<=.0005).sum()),motion_pass=int((error[...,None]*scale<=.30).sum()),
            peak_pass=int((abs(motion-(-5.6 if r==24 else 8.6))<=.30).sum()))
    check(result,"case label")
    print(json.dumps(result,separators=(",",":"),allow_nan=False))


if __name__=="__main__":
    import resource
    resource.setrlimit(resource.RLIMIT_AS,(1850*1024**2,)*2)
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
