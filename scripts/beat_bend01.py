"""Probe additional propagation channels using the actual straight section tensors."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scripts import circuit01 as guide, review_bend01 as review

b,c = guide.b,guide.c
ROOT = b.ROOT/"beat"
PLAN = b.ROOT/"beat-plan.txt"
PIN = "8df24a3c765a4198611d35cbbb18ffcda3877da52cfe5aa86e77bfa6eb174227"


def verify():
    if c.sha(PLAN)!=PIN or b.prediction()!=b.FORECAST.read_bytes():
        raise ValueError("Different plan")


def cross_section(m):
    import h5py
    _,_,path,info,_ = b.sources(m)
    dims = (22*m-1,11*m//2-1,5*m//4+1)
    with TemporaryDirectory(dir=b.ROOT) as tmp:
        p = Path(tmp)/"tensor.h5"
        with gzip.open(path) as f,p.open("xb") as g:
            shutil.copyfileobj(f,g)
        if c.sha(p)!=info["file"]:
            raise ValueError("Mask")
        with h5py.File(p) as h:
            z = h["chi1inv"]
            sections = {}
            for (j,d),sl in c.parent.w.blocks(h["num_chi1inv"][:],len(z)):
                if sl.stop-sl.start!=np.prod(dims):
                    continue
                if (j,d) not in ((0,0),(1,1),(4,2)):
                    if np.any(z[sl]):
                        raise ValueError("Nonzero off-diagonal")
                    continue
                v = z[sl].reshape(dims)
                axes = [(2*np.arange(n)+u+int(i==d)) for i,(n,u) in enumerate(zip(dims,
                                                 (-22*m+2,-11*m//2+2,-2)))]
                check, = [x for x in info["checks"] if x[0]==j and x[1]==d]
                idx = tuple(np.flatnonzero(a==round(2*m*s)).item() for a,s in zip(axes,check[2]))
                if v[idx]!=check[-1]:
                    raise ValueError((d,idx,v[idx],check[-1]))
                x,y,z2 = axes
                middle = abs(x-9.5*m)<m
                pair = v[middle]
                np.testing.assert_array_equal(pair,np.broadcast_to(pair[0],pair.shape))
                sections[d] = y,z2,pair[0].copy()
    return sections


def lattice(m,box,sections):
    axes = [np.arange(-w*m//2,w*m//2+1)/m for w in box]
    rows = []
    for d in range(3):
        yy,zz,data = sections[d]
        def samples(grid,axis):
            sites = grid[1:-1] if d!=axis else (grid[:-1]+grid[1:])/2
            widths = np.diff(grid) if d==axis else (grid[2:]-grid[:-2])/2
            return np.rint(2*m*sites).astype(int),widths
        y,dy = samples(axes[0],1)
        z,dz = samples(axes[1],2)
        yi = np.flatnonzero(abs(y)<=2*m)
        zi = np.flatnonzero(abs(z)<=m)
        a = ((y[yi]-yy[0])//2).astype(int)
        v = ((abs(z[zi])-zz[0])//2).astype(int)
        np.testing.assert_array_equal(yy[a],y[yi])
        np.testing.assert_array_equal(zz[v],abs(z[zi]))
        eps = np.full((len(y),len(z)),1.45**2)
        eps[np.ix_(yi,zi)] = 1/data[np.ix_(a,v)]
        if abs(eps[m//2,m//2]-1.45**2)>1e-12 or np.max(eps)<12:
            raise ValueError("Missing core")
        rows.append(eps*np.outer(dy,dz))
    return axes,rows


def character(e,beta,omega,m,box,weight):
    m1,n = m*box[0],m*box[1]
    a,u,v = [x.reshape(g.shape) for x,g in zip(np.split(e,np.cumsum([w.size for w in weight])[:-1]),weight)]
    A,U,V = np.pad(a,1),np.pad(u,((0,0),(1,1))),np.pad(v,((1,1),(0,0)))
    x = (np.diff(V,axis=0)-np.diff(U))/m
    t = (np.diff(A[1:-1])*m-beta*v)/m**2
    l = (beta*u-np.diff(A[:,1:-1],axis=0)*m)/m**2
    second = (-np.diff(t)*m+np.diff(l,axis=0)*m,np.diff(x)*m+beta*l,-np.diff(x,axis=0)*m-beta*t)
    flux = float(np.real((u.conj()*l).sum()-(v.conj()*t).sum())/(2*omega))
    err,scale = 0.,0.
    for g,s,h in zip((a,u,v),second,weight):
        err += np.sum(abs(s/omega**2-h*g)**2/h)
        scale += np.sum(h*abs(g)**2)
    residual = float(np.sqrt(err/scale))
    te = float((abs(u)**2).sum()/((abs(u)**2).sum()+(abs(v)**2).sum()))
    ref = max(np.linalg.norm(u),1e-30)
    signs = [float(np.linalg.norm(u-g)/ref) for g in (u[:,::-1],u[::-1],-u[::-1])]
    return residual,flux,te,signs


def modes(m,box,frequency,sections):
    from scipy.sparse.linalg import eigs
    dt = .5/m
    omega = 2*np.sin(np.pi*dt*frequency)/dt
    (y,z),mass = lattice(m,box,sections)
    matrix,reconstruct = guide.pencil(y,z,np.ones((len(y)-1,len(z)-1)),2*np.pi/omega,
                                      np.concatenate([v.ravel() for v in mass]))
    start = np.random.default_rng(351).standard_normal(matrix.shape[0])
    lam,u = eigs(matrix.tocsc(),k=12,sigma=(omega*3.475)**2,ncv=40,v0=start,tol=1e-12)
    b0 = np.sqrt(lam)
    physical = 2*m*np.arcsin(b0/(2*m))/(2*np.pi*frequency)
    error = np.linalg.norm(matrix@u-u*lam,axis=0)/(abs(lam)*np.linalg.norm(u,axis=0))
    fields = reconstruct(u,b0)
    records = []
    for i in np.argsort(-physical.real):
        index = physical[i]
        a,flux,te,(z,even,odd) = character(fields[i],b0[i],omega,m,box,mass)
        sign = 0
        if (error[i]<=1e-8 and a<=1e-8 and flux>0 and te>=.65 and z<=.06
                and 1.45<index.real<3.48 and abs(index.imag)<=1e-10):
            sign = 1 if even<=.06 else (-1 if odd<=.06 else 0)
        records.append([float(index.real),sign,a,float(error[i]),flux,te,z,even,odd,float(index.imag)])
    return records


def rates(m):
    verify()
    ROOT.mkdir(exist_ok=True)
    path = ROOT/f"modes{m}.json"
    identity = dict(plan=PIN,mesh=m,script=c.sha(Path(__file__)),pencil=c.sha(Path(guide.__file__)))
    if not path.exists():
        sections = cross_section(m)
        bands = []
        for f in c.model()["frequency_per_um"]:
            rows = [modes(m,box,f,sections) for box in guide.BOXES]
            bands.append(rows)
            print(m,f,[[z[:2] for z in v if z[1]] for v in rows],flush=True)
        c.native.atomic_json(path,dict(identity,bands=bands))
        with path.with_suffix(".sha256").open("x") as g:
            g.write(c.sha(path))
    data = c.read(path)
    if c.sha(path)!=path.with_suffix(".sha256").read_text() or any(data[k]!=v for k,v in identity.items()):
        raise ValueError("Different modes")
    return data


def observed(m,L):
    path = b.ROOT/"exact"/f"{m}-{L}"/"review.json.gz"
    with gzip.open(path) as f:
        row = json.load(f)
    if row["review"]!=c.sha(Path(review.__file__)):
        raise ValueError(path)
    return b.r.column(row["row"]["s"]),np.array(row["details"]["patch"])@[1,1j]


def inputs(m,rates):
    col,beta,lead = b.rates(m)
    f = np.asarray(c.model()["frequency_per_um"])
    s = np.full((3,2,3),np.nan)
    for i,bands in enumerate(rates["bands"]):
        for j,rows in enumerate(bands):
            even,odd = [[v[0] for v in rows if v[1]==sign] for sign in (1,-1)]
            if even and odd:
                s[i,j,:2] = even[0],odd[0]
            if len(even)>1:
                s[i,j,2] = even[1]
    angular = s*(2*np.pi*f[:,None,None])
    error = 19*(angular[:,:,:2]-beta[:,None,:])
    box = 19*np.diff(angular,axis=1)[:,0]
    delta = angular[:,1,2]-angular[:,1,0]
    ok = (abs(error)<=.12).all(axis=(1,2))&(abs(box)<=.12).all(axis=1)
    short,long = [review.parity(b.transfer(col[:,:2],sign*2*(beta-lead[:,None]))[0])[:,0]
                  for sign in (-1,1)]
    actual = review.parity(observed(m,1)[0])[:,0]
    ok &= (abs(np.angle(actual/short))<=np.pi/2).all(axis=0)
    ok &= (np.min(abs(np.stack([actual,short,long]))**2,axis=(0,1))>.02)
    a = np.sqrt(actual[0]/short[0])-1
    def correct(d):
        e,o = long
        t = e*(1-np.exp(1j*d)*a)**2
        return np.stack([t-o,t+o],axis=1)/2
    def clean(x):
        z = np.asarray(x)
        return np.where(np.isfinite(z),z,None).tolist()
    return dict(valid=ok.tolist(),err=clean(error),box=clean(box),delta=clean(delta),
                main=clean(c.native.as_pairs(correct(delta))),fixed=c.native.as_pairs(correct(-np.pi)),
                original=c.native.as_pairs(b.transfer(col[:,:2],2*(beta-lead[:,None]))[0]))


def predict(m):
    x = inputs(m,rates(m))
    p = ROOT/f"prediction{m}.json"
    if not p.exists():
        with p.open("x") as f:
            json.dump(x,f,allow_nan=False)
        with p.with_suffix(".sha256").open("x") as f:
            f.write(c.sha(p))
    if c.sha(p)!=p.with_suffix(".sha256").read_text() or c.read(p)!=x:
        raise ValueError("Prediction changed")
    print(c.sha(p),x["valid"],x["delta"],flush=True)


if __name__=="__main__":
    predict(int(sys.argv[1]))
