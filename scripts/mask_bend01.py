"""Independent coverage check of a translated bent coupler against physical coordinates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import shutil
from hashlib import sha256
import h5py
import numpy as np
from scripts import bend01 as b, splice_bend01 as splice
c = b.c
PLAN = b.PLAN.with_name("circuit01-mask.txt")
PIN = "2e2fb3054385b60c36f1a5e957c73f0fbeff24fc3c64833517310a9b3d9d520b"


def mask(m,L):
    if c.sha(PLAN)!=PIN:
        raise ValueError("Plan")
    p=b.ROOT/f"exact/{m}-{L}/stage.json"
    key=c.read(p)["key"]
    model,_,file,info,_=b.sources(m)
    cfg,_=b.geometry(model,L)
    shape,_,axes,_=c.parent.w.fd.grid(cfg,m)
    # Only the measured changes near z=0 need to be integrated. Use the same
    # electric dual cells and polygon integrator without shifting a single slice.
    z0=np.flatnonzero(abs(axes[2])<.7)
    tensor=c.parent.w.extruded_yee(cfg,m,[*axes[:2],axes[2][z0]],cfg["polygons"])
    dims=(22*m-1,11*m//2-1,5*m//4+1)
    with TemporaryDirectory(dir=b.ROOT) as tmp:
        path=Path(tmp)/"parent.h5"
        with gzip.open(file) as src,path.open("xb") as dst:
            shutil.copyfileobj(src,dst)
        if c.sha(path)!=info["file"]:
            raise ValueError("Old file")
        with h5py.File(path) as h:
            a=h["chi1inv"][:]
            layout=h["num_chi1inv"][:]
    if sha256(a).hexdigest()!=key["original"]:
        raise ValueError("Baseline")
    records=[]
    for (j,d),sl in c.parent.w.blocks(layout,len(a)):
        if sl.stop-sl.start!=np.prod(dims) or (j,d) not in ((0,0),(1,1),(4,2)):
            continue
        v=a[sl].reshape(dims)
        coords=[(2*np.arange(n)+u+int(i==d)) for i,(n,u) in enumerate(zip(dims,(-22*m+2,-11*m//2+2,-2)))]
        probe, = [r for r in info["checks"] if r[0]==j and r[1]==d]
        row=tuple(np.flatnonzero(u==round(2*m*s)).item() for u,s in zip(coords,probe[2]))
        if v[row]!=probe[-1]:
            raise ValueError("Offset")
        x,y,z=[r/(2*m) for r in coords]
        measured=splice.slide(v,x,m,L)
        np.testing.assert_array_equal(v[abs(x)>=9.5],measured[abs(x)>=9.5])
        v[:]=measured
        indices=[(r+shape[i])//2 for i,r in enumerate(coords)]
        for i in range(3):
            np.testing.assert_allclose(axes[i][indices[i]]-(d!=i)*.5/m,coords[i]/(2*m),rtol=0,atol=1e-14)
        r=abs(abs(coords[0])-int(9.5*m))-L*m
        ix=np.flatnonzero((r>=-2)&(r<=4.5*m+2))
        iy,iz=np.flatnonzero(abs(y)<=2),np.flatnonzero(abs(z)<=.5)
        expected=1/tensor[d][np.ix_(indices[0][ix],indices[1][iy],indices[2][iz]-z0[0])]
        sample=v[np.ix_(ix,iy,iz)]
        error=np.max(abs(expected-sample))
        # Independent interpolation of the centreline without changing the stored polygon.
        g=np.array(sorted(cfg['polygons'][0]))
        centre=abs(np.interp(x,g[::2,0],(g[::2,1]+g[1::2,1])/2))
        u=abs(abs(y[None,:])-centre[:,None])-.25
        w=abs(z)-.125
        inner=(u[:,:,None]<=-2/m)&(w<=-1/m)
        outer=(u[:,:,None]>=2/m)|(w>=1/m)
        si=np.max(abs(v[inner]-1/3.48**2))
        ox=np.max(abs(v[outer]-1/1.45**2))
        records.append(dict(component=int(d),interface=[sample.size,float(error)],
                       silicon=[int(inner.sum()),float(si)],oxide=[int(outer.sum()),float(ox)],
                       passed=bool(max(error,si,ox)<=5e-7)))
    if len(records)!=3 or sha256(a).hexdigest()!=key["active"]:
        raise ValueError("Shifted tensor")
    return dict(plan=PIN,worker=c.sha(Path(__file__)),stage=c.sha(p),mesh=m,L=L,rows=records)
