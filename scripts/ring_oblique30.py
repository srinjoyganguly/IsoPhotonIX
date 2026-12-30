"""Ideal rail at a Cartesian tangent, harmonic Yee H field in a periodic chart."""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import lsq_linear
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from scripts.reciprocal_ring_wall import OFFSETS
from scripts.ring_grid_z import EV, checked_parent, digest, key, read
from scripts.ring_wall_tensor import in_plane_inverse

SI,OX=3.48**2,1.44**2
BANDS=("bus","tangent","shifted")


def check(ok,name):
    if not ok:
        raise ValueError(name)


def fit(f,g,x,y,a,b,s,o):
    """Collapse the four shared links and static jump objective per lattice orbit."""
    n=len(f)
    r,j=np.indices((4,n))
    k=(j-np.array([i-h for i,h in OFFSETS])[:,None])%n
    near=lambda u:(u>1e-10)&(u<1-1e-10)
    cap=np.minimum(np.sqrt(np.maximum(a[j]-1/SI,0)*np.maximum(b[k]-1/SI,0)),
                   np.sqrt(np.maximum(1-a[j],0)*np.maximum(1-b[k],0)))/4
    off=lambda u:in_plane_inverse(u,x,y,s,o,SI,OX,1)[1]
    old=np.clip((off(f)[j]+off(g)[k])/8,-cap,cap)
    use=(cap>1e-12)&(near(f)[j]|near(g)[k])
    tang=lambda u:s*(u*SI+1-u)+o*OX+(1-s-o)
    norm=lambda u:1/(s/(u/SI+1-u)+o*OX+(1-s-o))
    u,v=tang(f),tang(g)
    rhs=np.r_[x*(norm(f)-a),y*(a*u-1),y*(norm(g)-b),x*(1-b*v)]
    rows=np.r_[j,j+n,k+2*n,k+3*n]
    coeff=np.r_[np.full(j.shape,y),x*v[k],np.full(j.shape,x),-y*u[j]]
    mat=sp.coo_matrix((coeff.ravel(),(rows.ravel(),np.tile((r*n+j).ravel(),4))),
                      shape=(4*n,4*n)).tocsc()
    idx=np.flatnonzero(use)
    rhs-=mat@np.where(use,0,old).ravel()
    A=mat[:,idx].toarray()*cap[use]
    A=np.vstack((A,1e-5*np.eye(len(idx))))
    rhs=np.r_[rhs,1e-5*old[use]/cap[use]]
    w=lsq_linear(A,rhs,bounds=(-1,1),method="bvls",tol=1e-14)
    scale=np.linalg.norm(A,axis=0)
    z=w.x*scale
    error=max(abs(z-np.clip(z-A.T@w.fun/scale,-scale,scale)))
    check(w.success and error<=2e-6,"link gradient")
    old[use]=cap[use]*w.x
    margin=np.min(16*(cap**2-old**2))
    check(margin>=-2e-7,"pair bound")
    return old,error,margin


def area(p,r,diag):
    """CDF of the normal coordinate inside a Yee dual square."""
    def cdf(t):
        if not diag:
            return np.clip(t+.5,0,1)
        q=.5*np.maximum(1-abs(t),0)**2
        return np.where(t>0,1-q,q)
    width=.2*r*np.sqrt(1+int(diag))
    return np.clip(cdf(width-p)-cdf(-width-p),0,1)


def material(r,crop,z,kind):
    diag=kind!="bus"
    x,y=(-1/np.sqrt(2),1/np.sqrt(2)) if diag else (0,1)
    n,m=np.ceil([crop*r/y,crop*r]).astype(int)
    origin=3.1*r/y-.5+.5*(kind=="shifted") if diag else -3.6*r
    p=np.arange(-n,n)-(origin-round(origin))
    f,g,h=[area(p+d,r,diag) for d in (-.5*diag,.5,0)]
    def mix(offset):
        lo=np.arange(-m,m)+offset-z-.5
        return (np.clip(np.minimum(lo+1,.09*r)-np.maximum(lo,-.09*r),0,1),
                np.clip(-.09*r-lo,0,1))
    s,o=mix(0)
    def inv(u,i):
        return in_plane_inverse(u[:,None],x,y,s,o,SI,OX,1)[i]
    a,b=inv(f,0),inv(g,2)
    links=np.zeros((4,*a.shape))
    error=margin=0.
    if diag:
        for k in np.where(s>1e-12)[0]:
            links[:,:,k],e,l=fit(f,g,x,y,a[:,k],b[:,k],s[k],o[k])
            error=max(e,error)
            margin=min(l,margin)
    s,o=mix(.5)
    col=1/(o/OX+1-o-s+s/SI)
    c=1/(h[:,None]*col+(1-h[:,None])/(o/OX+1-o))
    return np.array([a,b,c]),links,dict(gradient=error,margin=margin)


def operators(beta,r,D,L,diag):
    u,v=D.shape[1:]
    idx=np.arange(u*v).reshape(u,v)
    I=sp.eye(u*v,format="csr")
    def shift(dp,dz=0):
        return I[np.roll(idx,(-dp,-dz),axis=(0,1)).ravel()]
    t=np.exp(1j*beta/(r*np.sqrt(1+int(diag))))
    X=r*(t*shift(-int(diag))-I)
    Y=r*((t if diag else 1)*shift(1)-I)
    Z=r*(shift(0,1)-I)
    C=sp.bmat([[None,-Z,Y],[Z,None,-X],[-Y,X,None]],format="csr")
    a,b,c=(sp.diags(row.ravel()) for row in D)
    K=None
    if diag:
        K=sum(t**(i+j)*sp.diags(l.ravel())@shift(j-i) for (i,j),l in zip(OFFSETS,L))
    M=sp.bmat([[a,K,None],[K.getH() if diag else None,b,None],[None,None,c]],format="csr")
    return C,M

def solve(r,crop,z,kind,dt,k0,eps):
    diag=kind!="bus"
    D,L,log=material(r,crop,z,kind)
    if not diag:
        _,u,v=D.shape
        i,j=eps.shape[1:]
        i=i//2+round(-3.6*r)-u//2
        j=j//2-v//2
        error=np.max(abs(1/D-eps[:,i:i+u,j:j+v]))
        check(error<=2e-5,"native axial permittivity")
        log["epsilon"]=error
    omega2=(2*np.sin(k0*dt/2)/dt)**2
    sigma=.975*omega2
    beta=1.93*k0
    prev=None
    start=np.random.default_rng(231).normal(size=D.size)
    log["steps"]=[]
    for _ in range(7):
        C,M=operators(beta,r,D,L,diag)
        A=(C@M@C.getH()).tocsc()
        A.eliminate_zeros()
        check(abs(A-A.getH()).max()<=1e-10,"not Hermitian")
        lu=splu(A-sigma*sp.eye(A.shape[0],format="csc"),permc_spec="MMD_AT_PLUS_A")
        op=LinearOperator(A.shape,matvec=lu.solve,dtype=A.dtype)
        vals,H=eigsh(A,k=3,sigma=sigma,OPinv=op,v0=start,tol=1e-10,ncv=14)
        del op,lu
        E=(M@(C.getH()@H)).reshape((*D.shape,3))
        en=(np.roll(E[1],1,axis=0)-E[0])/np.sqrt(2) if diag else E[1]
        ratio=lambda v:np.sum(abs(v)**2,axis=(0,1))
        te=ratio(en)/(ratio(en)+ratio(E[2]))
        scale=r*np.sqrt(1+int(diag))
        light=(2*scale*np.sin(beta/(2*scale)))**2/OX
        chosen=np.flatnonzero((vals>0)&(vals<light)&(te>.65))
        check(len(chosen)==1,"ambiguous branch")
        i=chosen[0]
        h,ev=H[:,i],vals[i]
        overlap=1. if prev is None else abs(np.vdot(prev,h))
        residual=np.linalg.norm(A@h-ev*h)/ev
        def ray(d):
            B,W=operators(beta+d,r,D,L,diag)
            v=B.getH()@h
            return np.vdot(v,W@v).real
        slope=(ray(.0001)-ray(-.0001))/.0002
        check(beta>1.4441*k0 and slope>0 and overlap>.95 and residual<=1e-8,"lost mode")
        log["steps"].append([float(v) for v in (beta/k0,ev,te[i],residual,overlap,slope)])
        print(log["steps"][-1],flush=True)
        if abs(ev/omega2-1)<=1e-8:
            return dict(log,index=beta/k0,relative_mismatch=abs(ev/omega2-1))
        beta+=(omega2-ev)/slope
        prev=h
    raise ValueError("no root")


def setup(root,r,z):
    data=checked_parent(root,r) if z else root/"ring-grid-z"/str(r)
    m,p=read(data,key(r,"bottom-reference"))
    g=m["config"]["geometry"]
    check(g["vertical_center_shift_cells"]==z and g["resolution"]==r,"placement")
    forecast=EV/"ring-grid-z-forecast.json"
    source=EV/"ring-grid-z-result.json.gz"
    plan=EV/"ring-oblique30.md"
    check(digest(forecast)=="b1b56f4e36081d0f1c04a2afbe4d5b9d3033c3daee0e17f6b4898a36f8dcf2f5"
          and digest(source)=="8c297256d35bfee59c2f89dd607114830f12dfd60f4dcd9bfacc255db242130e",
          "parent digest")
    import gzip
    d=json.loads(gzip.decompress(source.read_bytes()))["meshes"][str(r)]
    if not z:
        check(d["audit"]["timing"]["bottom-reference"]["field_sha256"]==m["arrays_sha256"],"source")
    files=[Path(__file__),plan,source,forecast,p,p.with_suffix(".json")]
    files+=[EV.parents[1]/"scripts"/n for n in ("ring_wall_tensor.py","reciprocal_ring_wall.py")]
    pins={f.name:digest(f) for f in files}
    return p,pins,m["native"]["time_step_um_c"],json.loads(forecast.read_bytes())["meshes"][str(r)]


def case(args):
    r,crop,z,kind=args.r,args.crop,args.z,args.kind
    p,pins,dt,model=setup(args.data,r,z)
    with np.load(p) as a:
        eps=a["permittivity_cross_section"]
    result=solve(r,crop,z,kind,dt,2*np.pi/model["lambda_um"],eps)
    with args.output.open("x") as f:
        json.dump(dict(inputs=pins,case=[r,crop,z,kind],result=result),f,allow_nan=False)


if __name__=="__main__":
    import resource
    cap=1850*1024**2
    resource.setrlimit(resource.RLIMIT_AS,(cap,cap))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("r",type=int,choices=[24,28])
    parser.add_argument("crop",type=float,choices=[1.45,1.65])
    parser.add_argument("z",type=float,choices=[0,.5])
    parser.add_argument("kind",choices=BANDS)
    parser.add_argument("output",type=Path)
    case(parser.parse_args())
