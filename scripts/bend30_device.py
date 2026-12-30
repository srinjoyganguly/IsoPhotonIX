"""Reconstruct each structure from the polygons and check the two earlier meshes."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from scripts import bend30_clock as c, transfer_bend as w
from scripts.bend30_bands import PRED
from scripts.calibrate_multiport import atomic_json,build_simulation


def prepare(mp,m,folder):
    import h5py
    model=c.model()
    folder.mkdir()
    shape,_,axes,_=w.fd.grid(model,m)
    tensor=w.extruded_yee(model,m,axes,model["polygons"])
    s,_=build_simulation(mp,model,3,m,False)
    file=folder/"structure.h5"
    s.dump_structure(str(file))
    g=s.structure.get_chunk_volumes()[17]
    dims=np.array([g.nx(),g.ny(),g.nz()])+1
    if [g.stride(j) for j in range(3)]!=[dims[1]*dims[2],dims[2],1]:
        raise ValueError("Stride")
    checks=[]
    with h5py.File(file,"r+") as f:
        a=f["chi1inv"][:]
        original=sha256(a).hexdigest()
        off=set()
        for (j,d),sl in w.blocks(f["num_chi1inv"][:],len(a)):
            j,d=int(j),int(d)
            if (j,d) in ((0,1),(1,0)):
                if np.any(a[sl]):
                    off.add((j,d))
                a[sl]=0.
            if sl.stop-sl.start!=dims.prod() or (j,d) not in ((0,0),(1,1),(4,2)):
                continue
            xyz=[g.iloc(j,0).in_direction(i)+2*np.arange(n) for i,n in enumerate(dims)]
            idx=[(v+shape[i])//2 for i,v in enumerate(xyz)]
            x,y,z=[v/(2*m) for v in xyz]
            for i,v in enumerate((x,y,z)):
                np.testing.assert_allclose(axes[i][idx[i]]-(d!=i)*.5/m,v,atol=1e-14,rtol=0)
            new=1/tensor[d][np.ix_(*idx)]
            np.testing.assert_array_equal(new,1/tensor[d][np.ix_(idx[0],idx[1],shape[2]-idx[2]-(d==2))])
            u=np.rint(abs(abs(x)-4.75)*2*m)
            mask=((u>=2*m-2)&(u<=6.5*m+2))[:,None,None]&(abs(y)<=2)[None,:,None]&(abs(z)<=.5)
            v=a[sl].reshape(dims)
            k=int(np.argmax(mask*abs(v-new)))
            q=np.unravel_index(k,dims)
            r=[float(h[i]) for h,i in zip((x,y,z),q)]
            np.testing.assert_allclose([g.loc(j,k).in_direction(i) for i in range(3)],r,atol=1e-14,rtol=0)
            w.probe(mp,s,[(j,d,r,v[q])])
            v[mask]=new[mask]
            checks.append([j,d,r,float(v[q])])
        active=sha256(a).hexdigest()
        if len(off)!=2 or len(checks)!=3 or original==active or not np.isfinite(a).all():
            raise ValueError("Invalid diagonals")
        f["chi1inv"][:]=a
    imported=sha256(tensor).hexdigest()
    del a,v,tensor,new,mask
    if m in (16,20):
        prior=c.parent.inputs(m,False)[4]
        if prior["original"]!=original or prior["active"]!=active:
            raise ValueError("Tensor replication")
    s.load_structure(str(file))
    verify(s,folder,checks,mp)
    info=dict(mesh=m,plan=c.sha(c.PLAN),worker=c.sha(Path(__file__)),file=c.sha(file),checks=checks,
              original=original,active=active,imported=imported)
    atomic_json(folder/"material.json",info)
    s.reset_meep()
    print(info)


def verify(s,folder,checks,mp):
    import h5py
    with TemporaryDirectory(dir=folder) as tmp:
        p=Path(tmp)/"copy.h5"
        s.dump_structure(str(p))
        with h5py.File(folder/"structure.h5") as a,h5py.File(p) as b:
            if set(a)!=set(b) or any(a[k].dtype!=b[k].dtype or not np.array_equal(a[k][()],b[k][()]) for k in a):
                raise ValueError("Structure readback")
    w.probe(mp,s,checks)


def material(m):
    folder=c.ROOT/f"mask{m}"
    p=folder/"material.json"
    d=c.read(p)
    if (d["worker"]!=c.sha(Path(__file__)) or d["plan"]!=c.sha(c.PLAN)
            or d["mesh"]!=m or d["file"]!=c.sha(folder/"structure.h5")):
        raise ValueError(p)
    return d,c.sha(p)


def bound(peak,incident,history):
    # The auxiliary output must not relax the original incident-only DFT check.
    # From step norm d*new_peak, new_peak <= old_peak/(1-d).
    if not peak>=incident>0 or any(not 0<=z<1 for z in history[1:]):
        raise ValueError("Unbounded increment")
    return peak/incident/np.prod(1-np.asarray(history[1:]))*max(history[-2:])


def incident_bound(ref,stage):
    cp=c.read(ref/"checkpoint.json")
    raw=ref/(cp["slot"]+".npz")
    h=stage["history"]
    if (cp["history"]!=h[:len(cp["history"])] or cp["sha"][1]!=stage["series"][-1][2]
            or c.sha(raw)!=cp["sha"][1]):
        raise ValueError("DFT snapshot")
    with np.load(raw) as a:
        value=bound(cp["norm"],np.linalg.norm(np.r_[a["E3"],a["H3"]]),
                    [v[2] for v in h[len(cp["history"])-1:]])
    if not 0<=value<=.002:
        raise ValueError(value)
    return value


def device(mp,m):
    from meep.simulation import FluxData
    folder=c.ROOT/f"device{m}"
    key=c.key(mp,m)
    model=c.model()
    ref=c.ROOT/f"ref{m}"
    stage=c.read(ref/"stage.json")
    if stage["key"]!=key or not c.parent.settled(stage["stage"],m) or c.sha(ref/"fields.npz")!=stage["raw"]:
        raise ValueError("Reference")
    print("Incident DFT upper bound",incident_bound(ref,stage["stage"]),flush=True)
    d,_=material(m)
    key.update(masks=[material(n)[1] for n in (16,20,24,28)],prediction=c.sha(PRED),reference=c.sha(ref/"stage.json"))
    folder.mkdir(exist_ok=True)
    s,mon=build_simulation(mp,model,3,m,False)
    mask=c.ROOT/f"mask{m}"
    s.load_structure(str(mask/"structure.h5"))
    verify(s,mask,d["checks"],mp)
    with np.load(ref/"fields.npz") as a:
        s.load_minus_flux_data(mon[3],FluxData(E=a["E3"],H=a["H3"]))
    c.save(s,mon,folder,key)
    s.reset_meep()


if __name__=="__main__":
    mp=c.solver()
    mp.verbosity(0)
    m=int(sys.argv[1])
    if sys.argv[2:]==["prepare"]:
        prepare(mp,m,c.ROOT/f"mask{m}")
    else:
        device(mp,m)
