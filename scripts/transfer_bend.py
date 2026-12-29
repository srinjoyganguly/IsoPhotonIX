"""Bend-only replacement on the native staggered inverse dielectric grid."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import resource
from time import perf_counter

import numpy as np
from scripts import measure_bend_r20 as fine, calibrate_fdtdx_multiport as fd
from scripts.measure_bend_xy import blocks,solver,native,digest
from scripts.phase_polygon_material import extruded_yee

PLAN=fine.PLAN.with_name("circuit-bend-transfer.json")
RESULT=fine.PLAN.with_name("circuit-bend-r20.json.gz")
GAP=PLAN.with_name("circuit-gap-phase-protocol.json")


def inputs(m):
    p=json.loads(PLAN.read_bytes())
    for f,k in ((fine.PLAN,"r20"),(RESULT,"results"),(GAP,"gap")):
        if digest(f)!=p[k]:
            raise ValueError(f)
    for f,h in json.loads(GAP.read_bytes())["sha256"].items():
        if digest(Path(f))!=h:
            raise ValueError(f)
    a,b=fine.inputs(1)
    return (a,b) if m==20 else (fine.base.control(),fine.base.REF)


def probe(mp,sim,checks):
    for c,d,xyz,value in checks:
        if abs(sim.fields.get_chi1inv(c,d,mp.vec(*xyz))-value)>1e-10:
            raise ValueError((c,d,xyz,value))


def prepare(mp,m,root,model):
    import h5py
    shape,_,axes,_=fd.grid(model,m)
    t=extruded_yee(model,m,axes,model["polygons"])
    archive=Path("datasets/hierarchy-fdtdx"+("-fine" if m==20 else ""))
    if fd.digest(t)!=json.loads((archive/"cpu-modes.json").read_bytes())["full_tensor_sha256"]:
        raise ValueError("Mask mismatch")
    s=mp.Simulation(cell_size=mp.Vector3(*model["cell"]),resolution=m,symmetries=[mp.Mirror(mp.Z)],
                    boundary_layers=[mp.PML(.75)])
    s.init_sim()
    volumes=s.structure.get_chunk_volumes()
    g=volumes[17]
    dims=np.array([g.nx(),g.ny(),g.nz()])+1
    if [g.stride(i) for i in range(3)]!=[dims[1]*dims[2],dims[2],1]:
        raise ValueError("Stride")
    folder=Path("datasets/circuit-bend-r20/1-cut" if m==20 else "datasets/circuit-junction-length/cut")
    old=json.loads((folder/"run.json").read_bytes())["material"]
    path=root/"transfer.h5"
    with gzip.open(folder/"structure.h5.gz") as z,path.open("xb") as f:
        shutil.copyfileobj(z,f)
    s.load_structure(str(path))
    checks=[]
    with h5py.File(path,"r+") as f:
        a=f["chi1inv"][:]
        if fd.digest(a)!=old["active"]:
            raise ValueError("Cut changed")
        for key,sl in blocks(f["num_chi1inv"][:],len(a)):
            c,d=map(int,key)
            if sl.stop-sl.start!=dims.prod() or (c,d) not in [(0,0),(1,1),(4,2)]:
                continue
            origin=g.iloc(c,0)
            start=np.array([origin.in_direction(i) for i in range(3)])
            xyz=[start[i]+2*np.arange(n) for i,n in enumerate(dims)]
            idx=[(u+shape[i])//2 for i,u in enumerate(xyz)]
            x,y,z=[v/(2*m) for v in xyz]
            for i,u in enumerate(xyz):
                np.testing.assert_allclose(axes[i][idx[i]]-(d!=i)*.5/m,u/(2*m),rtol=0,atol=1e-14)
            native_view=a[sl].reshape(dims)
            new=1/t[d][np.ix_(*idx)]
            np.testing.assert_array_equal(new,1/t[d][np.ix_(idx[0],idx[1],shape[2]-idx[2]-(d==2))])
            for yy,n in [(1.25,3.48),(0.,1.45)]:
                q=tuple(np.argmin(abs(v-r)) for v,r in ((x,-9.5),(y,yy),(z,0.)))
                if max(abs(v[q]-1/n**2) for v in (native_view,new))>1e-6:
                    raise ValueError("Straight calibration")
            u=np.rint(abs(abs(x)-4.75)*2*m)
            mask=((u>=2*m-2)&(u<=6.5*m+2))[:,None,None]&(abs(y)<=2)[None,:,None]&(abs(z)<=.5)
            j=int(np.argmax(mask*abs(native_view-new)))
            q=np.unravel_index(j,dims)
            r=[float(v[k]) for v,k in zip((x,y,z),q)]
            np.testing.assert_allclose([g.loc(c,j).in_direction(i) for i in range(3)],r,rtol=0,atol=1e-14)
            probe(mp,s,[(c,d,r,native_view[q])])
            native_view[mask]=new[mask]
            checks.append([c,d,r,float(native_view[q])])
        if len(checks)!=3:
            raise ValueError("Missing diagonals")
        f["chi1inv"][:]=a
    s.load_structure(str(path))
    probe(mp,s,checks)
    return dict(checks=checks,active=fd.digest(a),original=old["original"],file=digest(path),plan=digest(PLAN))


def main(root,m,preflight):
    mp=solver()
    import h5py
    from meep.simulation import FluxData
    model=inputs(m)[0]["model"]
    folder=root/str(m)
    ready=folder/"ready.json"
    if preflight:
        folder.mkdir()
        mp.verbosity(0)
        row=prepare(mp,m,folder,model)
        native.atomic_json(ready,dict(row,script=digest(Path(__file__))))
        return
    step=perf_counter()
    (folder/"started").touch(exist_ok=False)
    cfg,ref=inputs(m)
    for k in (16,20):
        d=json.loads((root/str(k)/"ready.json").read_bytes())
        if d["script"]!=digest(Path(__file__)) or d["plan"]!=digest(PLAN) or d["file"]!=digest(root/str(k)/"transfer.h5"):
            raise ValueError("Preflight")
    info=json.loads(ready.read_bytes())
    sim,mon=native.build_simulation(mp,model,1,m,False)
    for name in ("original","active"):
        if name=="active":
            sim.load_structure(str(folder/"transfer.h5"))
        tmp=folder/(name+".h5")
        sim.dump_structure(str(tmp))
        with h5py.File(tmp) as f:
            if fd.digest(f["chi1inv"][:])!=info[name]:
                raise ValueError(name)
    probe(mp,sim,info["checks"])
    with np.load(ref) as r:
        sim.load_minus_flux_data(mon[1],FluxData(E=r["E"],H=r["H"]))
        a=r["incident"]
    stage=native.run_until_settled(mp,sim,mon,model,300,32)
    raw=folder/"fields.npz"
    native.atomic_archive(raw,**{f"{c}{j}":getattr(sim.get_flux_data(p),c) for j,p in mon.items() for c in "EH"})
    s=[native.project(mp,sim,mon[i],p,model,-p["inward_sign"],m)[0]/a for i,p in enumerate(model["ports"])]
    native.atomic_json(folder/"run.json",dict(info,raw=digest(raw),device=stage,s=native.as_pairs(np.array(s).T),
        seconds=perf_counter()-step,KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(stage["steps"],stage["settled"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("mesh",type=int,choices=[16,20])
    p.add_argument("--prepare",action="store_true")
    a=p.parse_args()
    main(a.root,a.mesh,a.prepare)
