"""Outgoing Maxwell completions of prescribed transverse step traces."""
import gzip
import json
from pathlib import Path

import numpy as np
from numpy.linalg import norm

from backend import open_vector_modes as op
from scripts.check_weak_poles import B,K,R,RAW,DOC,digest

PLAN=DOC/"vector-eme-admittance-protocol.json"
N=6*R


def root(c,u,n):
    # (AB)^(-1/2) = exp(-i pi/4) (2/pi) integral (t² I - i AB)^(-1) dt
    from scipy.sparse import eye
    from scipy.sparse.linalg import splu
    x,w=np.polynomial.legendre.leggauss(n)
    j=eye(c.shape[0],format="csc")
    out=np.zeros_like(u,dtype=complex)
    for a,b in zip(x,w):
        t=8*(1+a)/(1-a)
        out+=b/(1-a)**2*splu(t*t*j-1j*c).solve(u)
    return out*(32/np.pi*np.exp(-.25j*np.pi))


def blocks(width):
    from scipy.sparse import bmat,diags,eye,kron
    x,h,f,d=op._axis(6,N,.5)
    i=eye(N)
    y,z,u,v=kron(f,i),kron(i,f),kron(d,i),kron(i,d)
    geom=dict(size_um=[width,.22],index=[3.4750055639285913,0])
    m,e,g=[diags(op._permittivity(s,t,1/R,1/R,geom,B,j).ravel())
           for j,(s,t) in enumerate(((x,x),(h,x),(x,h)))]
    l=diags(1/m.diagonal())/K
    a=bmat([[-y@l@v,K*eye(N*N)+y@l@u],[-K*eye(N*N)-z@l@v,z@l@u]])
    b=bmat([[u@z/K,-K*g-u@y/K],[K*e+v@z/K,-v@y/K]])
    q=op._mirror_embedding(N,N,"even-even")
    return q,q.T@a,b@q


def split(v):
    k=2*R*np.sin(np.pi*np.fft.fftfreq(N))
    low=k[:,None]**2+k**2<=K*K*B
    x=np.fft.ifft2(low*np.fft.fft2(v.reshape(2,N,N))).ravel()
    return np.column_stack((x,v-x))


def extend(w,p,de,dh):
    e,h=p
    q,a,b=blocks(w)
    c=(a@b).tocsc()
    u=np.column_stack((q.T@e,q.T@de,a@dh))
    r=root(c,u,48)
    t=root(c,np.hstack((u,r)),96)
    s,z=np.hsplit(t,2)
    def err(x,y):
        return max(norm(x-y,axis=0)/norm(y,axis=0))
    checks=[err(r,s),err(c@z,u),norm(b@s[:,0]-h)/norm(h)]
    print(w,checks,flush=True)
    return (np.column_stack((e,de,q@s[:,3:])),np.column_stack((h,b@s[:,1:3],dh))),checks


def flux(pair,x):
    e,f,h,g=[a for v in pair for a in np.split(v@x,2)]
    return np.sum(e*g.conj()-f*h.conj(),axis=0).real/(2*R*R)


def floors(pair,scale):
    (e,h),(f,g)=pair
    a=np.block([[e,-f],[-scale*h,-scale*g]])
    b=a[:,[0,5]].copy()
    b[:len(e)]*=-1
    n=norm(b,axis=0)
    result={}
    errors=[]
    for name,j in zip(("guided","low","high","joint"),([0],[0,1,3],[0,2,4],list(range(5)))):
        u=a[:,j+[i+5 for i in j]]
        x,_,rank,_=np.linalg.lstsq(u,b,rcond=1e-11)
        if rank!=u.shape[1]:
            raise ValueError("Dependent traces")
        f=norm(u@x-b,axis=0)/n
        q=np.linalg.qr(u)[0]
        errors.extend(abs(f-norm(b-q@(q.conj().T@b),axis=0)/n))
        total=sum(flux([v[:,j] for v in side],w) for side,w in zip(pair,np.vsplit(x,2)))
        result[name]=[f.tolist(),total.tolist(),bool(max(f)<=.10 and max(total)<=1.02)]
    return result,max(errors)


def run():
    import scipy
    plan=json.loads(PLAN.read_bytes())
    src=DOC/"vector-eme-matched-third-r32.json"
    if digest(src)!=plan["data"] or digest(Path(op.__file__))!=plan["operator"]:
        raise ValueError("Changed source")
    fields=[]
    for m in json.loads(src.read_bytes())["native_modes"]:
        b=m["binding"]
        p=RAW/f"side{b['side']}-mode{b['mode']}"/"fields.npz"
        if digest(p)!=m["arrays_sha256"] or not all(m["gates"].values()):
            raise ValueError(p)
        with np.load(p) as a:
            fields.append(np.stack([a[k][1:].ravel() for k in "EH"])*complex(*m["phase_gauge"]))
    e,h=norm(fields,axis=(0,2))
    weak=fields[2::3]
    diff=list(map(split,weak[0]-weak[1]))
    pair,checks=zip(*(extend(w,p,*diff) for w,p in zip((.50,.46),weak)))
    result,qr=floors(pair,e/h)
    valid=bool(qr<=1e-9 and np.all(np.asarray(checks)<=[1e-6,1e-6,1e-7]))
    return dict(protocol=digest(PLAN),script=digest(Path(__file__)),errors=checks,qr=qr,
                valid=valid,numpy=np.__version__,scipy=scipy.__version__,
                prediction=valid and [k for k,v in result.items() if v[-1]]==["joint"],
                floor_flux_gate=result)


if __name__=="__main__":
    data=json.dumps(run(),separators=(",",":"),allow_nan=False).encode()
    print(data.decode())
    p=DOC/"vector-eme-admittance.json.gz"
    if p.exists():
        if data!=gzip.decompress(p.read_bytes()):raise ValueError("Mismatch")
    else:
        with p.open("xb") as f:f.write(gzip.compress(data,mtime=0))
