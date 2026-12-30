"""Construct full-z devices at fixed, verified physical planes."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scripts import bend30_shift as z
from scripts import bend30_device as d

c,w=z.c,d.w


def verify(mp,s,q,folder,checks):
    import h5py
    with TemporaryDirectory(dir=folder) as tmp:
        path=Path(tmp)/"copy.h5"
        s.dump_structure(str(path))
        with h5py.File(folder/"structure.h5") as a,h5py.File(path) as b:
            if set(a)!=set(b):
                raise ValueError("Missing arrays")
            for name in a:
                x,y=a[name],b[name]
                if x.shape!=y.shape or x.dtype!=y.dtype:
                    raise ValueError(name)
                if x.ndim==0:
                    np.testing.assert_array_equal(x[()],y[()])
                else:
                    for i in range(0,len(x),1<<19):
                        np.testing.assert_array_equal(x[i:i+(1<<19)],y[i:i+(1<<19)])
    w.probe(mp,s,checks)
    z.check(mp,s,q,False)


def create(mp,q):
    import h5py
    model=z.model(q)
    m=z.M
    folder=z.ROOT/f"mask{q}"
    folder.mkdir(parents=True)
    s,_=c.native.build_simulation(z.Translation(mp,q),model,3,m,False)
    z.check(mp,s,q,False)
    file=folder/"structure.h5"
    s.dump_structure(str(file))
    g=s.structure.get_chunk_volumes()[26]
    dims=np.array([g.nx(),g.ny(),g.nz()])+1
    if not (dims[0]>20*m and dims[1]>5*m and dims[2]>2*m and
            [g.stride(i) for i in range(3)]==[dims[1]*dims[2],dims[2],1]):
        raise ValueError(dims)
    # Shift the Yee evaluation coordinates back to the material frame.
    shape,_,axes,_=w.fd.grid(dict(model,z_grid_origin_um=-z.offset(q)),m)
    tensor=w.extruded_yee(model,m,axes,model["polygons"])
    imported=sha256(tensor).hexdigest()
    checks=[]
    off=set()
    with h5py.File(file,"r+") as f:
        arr=f["chi1inv"]
        original=stream(arr)
        for (j,k),sl in w.blocks(f["num_chi1inv"][:],len(arr)):
            j,k=int(j),int(k)
            if (j,k) in ((0,1),(1,0)):
                if np.any(arr[sl]):
                    off.add((j,k))
                arr[sl]=0.
            if sl.stop-sl.start!=dims.prod() or (j,k) not in ((0,0),(1,1),(4,2)):
                continue
            xyz=[g.iloc(j,0).in_direction(i)+2*np.arange(n) for i,n in enumerate(dims)]
            idx=[(v+shape[i])//2 for i,v in enumerate(xyz)]
            x,y,h=[v/(2*m) for v in xyz]
            for i,v in enumerate((x,y,h-z.offset(q))):
                np.testing.assert_allclose(axes[i][idx[i]]-(k!=i)*.5/m,v,atol=1e-14,rtol=0)
            new=1/tensor[k][np.ix_(*idx)]
            reflected=shape[2]+q-idx[2]-(k==2)
            np.testing.assert_array_equal(new,1/tensor[k][np.ix_(idx[0],idx[1],reflected)])
            u=np.rint(abs(abs(x)-4.75)*2*m)
            mask=((u>=2*m-2)&(u<=6.5*m+2))[:,None,None]&(abs(y)<=2)[None,:,None]&(abs(h-z.offset(q))<=.5)
            block=arr[sl].reshape(dims)
            if not np.isfinite(block).all() or not np.isfinite(new).all():
                raise ValueError("Non-finite")
            n=int(np.argmax(mask*abs(block-new)))
            item=np.unravel_index(n,dims)
            r=[float(v[i]) for v,i in zip((x,y,h),item)]
            np.testing.assert_allclose([g.loc(j,n).in_direction(i) for i in range(3)],r,atol=1e-14,rtol=0)
            w.probe(mp,s,[(j,k,r,block[item])])
            block[mask]=new[mask]
            checks.append([j,k,r,float(block[item])])
            arr[sl]=block.ravel()
            del block,new,mask
        active=stream(arr)
        if len(off)!=2 or len(checks)!=3 or original==active:
            raise ValueError("Incomplete tensor")
    del tensor
    s.load_structure(str(file))
    verify(mp,s,q,folder,checks)
    receipt=dict(key=z.key(mp,q),worker=c.sha(Path(__file__)),file=c.sha(file),checks=checks,
                 original=original,active=active,imported=imported)
    c.native.atomic_json(folder/"material.json",receipt)
    s.reset_meep()
    print(receipt)


def stream(arr):
    h=sha256()
    for i in range(0,len(arr),1<<19):
        h.update(arr[i:i+(1<<19)])
    return h.hexdigest()


def material(mp,q):
    folder=z.ROOT/f"mask{q}"
    p=folder/"material.json"
    info=c.read(p)
    if (info["key"]!=z.key(mp,q) or info["worker"]!=c.sha(Path(__file__))
            or info["file"]!=c.sha(folder/"structure.h5")):
        raise ValueError(p)
    return info,c.sha(p)


def load(mp,q):
    info,_=material(mp,q)
    folder=z.ROOT/f"mask{q}"
    s,mon=c.native.build_simulation(z.Translation(mp,q,folder),z.model(q),3,z.M,False)
    verify(mp,s,q,folder,info["checks"])
    return s,mon


if __name__=="__main__":
    mp=c.solver()
    mp.verbosity(0)
    q=int(sys.argv[1])
    if sys.argv[2:]==["load"]:
        s,_=load(mp,q)
        s.reset_meep()
    else:
        create(mp,q)
