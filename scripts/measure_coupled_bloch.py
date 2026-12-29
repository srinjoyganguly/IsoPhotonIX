"""Measure signed quasi-TE dispersion in the central 124 nm gap section."""
import argparse
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from scripts.measure_short_coupler import LEAD, PLAN, control, digest, inputs, solver


def straight(mesh):
    prior=json.loads(LEAD.read_bytes())
    q=prior["qualification"][str(mesh)]
    stages=[s for s in prior["stages"] if s["mesh"]==mesh]
    if (not all(r["qualified"] for r in q) or not all(s["settled"] for s in stages)
            or sorted(s["launch"] for s in stages)!=["left_upper","right_upper"]):
        raise ValueError("Invalid signed straight controls")
    values=[]
    for i,row in enumerate(q):
        points=[s["channels"][i] for s in stages]
        if any(r["wavelength_um"]!=row["wavelength_um"] for r in points):
            raise ValueError("Different straight wavelengths")
        values.append((row["wavelength_um"],sum(r["late_Ey_index"] for r in points)/2))
    return values


def cases():
    result=[]
    for m in inputs()["meshes"]:
        cfg,_=control(m)
        central=sorted({int(round(1000*y)) for rail in cfg["model"]["polygons"] for x,y in rail if abs(x)==1})
        if central!=[-562,-62,62,562]:
            raise ValueError("Cross section mismatch")
        for p in (1,2):
            result.append(dict(mesh=m, k=1.675, sign=0, cells=p, pulse=1.675/3.48))
        for wave,n in straight(m):
            for sign in (1,-1):
                for offset in (-.045,0.,.045):
                    result.append(dict(mesh=m, k=n/wave+offset, sign=sign, cells=1, pulse=1/wave))
    return result


def launch(mp, cfg, target):
    m,k,s=cfg["mesh"],cfg["k"],cfg["sign"]
    core=mp.Medium(index=3.48)
    pulse=mp.GaussianSource(cfg["pulse"], fwidth=.085, cutoff=4)
    width,height=(7,4) if s else (2/m,2/m)
    sources,prisms=[],[]
    if s:
        for y,amp in ((-.312,1.),(.312,s)):
            vertices=[mp.Vector3(x,y+dy,-.125) for x,dy in ((-8.25,-.25),(8.25,-.25),(8.25,.25),(-8.25,.25))]
            prisms.append(mp.Prism(vertices,height=.25,material=core))
            sources.append(mp.Source(pulse,component=mp.Ey,center=mp.Vector3(0,y),amplitude=amp))
        probes=[-.312,.312,-1.062,1.062]
    else:
        sources=[mp.Source(pulse,component=mp.Ey,center=mp.Vector3(),size=mp.Vector3(0,width,height))]
        probes=[0,.25/m]
    sim=mp.Simulation(cell_size=mp.Vector3(cfg["cells"]/m,width,height),
            dimensions=3,resolution=m,Courant=.5,geometry=prisms,sources=sources,
            k_point=mp.Vector3(k),ensure_periodicity=False,
            boundary_layers=[mp.PML(.75,direction=d) for d in (mp.Y,mp.Z)] if s else [],
            symmetries=[mp.Mirror(mp.Z)] if s else [],
            default_material=mp.Medium(index=1.45) if s else core)
    times,values=[],[]
    def sample(state):
        if state.meep_time()>=110:
            times.append(state.meep_time())
            values.append([state.get_field_point(mp.Ey,mp.Vector3(0,y)) for y in probes])
    try:
        sim.run(mp.at_every(.25,sample),until=196.)
        section={}
        if s:
            for name in ("Ex","Ey","Ez","Hx","Hy","Hz"):
                section[name]=sim.get_array(center=mp.Vector3(),size=mp.Vector3(0,2.25,1),
                                            component=getattr(mp,name),cmplx=True)
        with target.open("xb") as f:
            np.savez_compressed(f,time=times,Ey_series=values,**section)
        return dict(dt=sim.fields.dt,steps=sim.timestep(),cells=int(sim.fields.gv.nx()*sim.fields.gv.ny()*sim.fields.gv.nz()))
    finally:
        sim.reset_meep()


def stage(root,i,cfg,mp=None):
    path=root/f"band{i}.json"
    raw=path.with_suffix(".npz")
    checksum=path.with_suffix(".sha256")
    identity=dict(cfg=cfg,worker=digest(Path(__file__)),protocol=digest(PLAN),target="CPU",version="1.35.0")
    if mp and not path.exists():
        start=perf_counter()
        info=launch(mp,cfg,raw)
        info.update(identity,seconds=perf_counter()-start,raw=digest(raw),cpu=sorted(os.sched_getaffinity(0)),
                    peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with path.open("x") as f:
            json.dump(info,f,allow_nan=False)
        with checksum.open("x") as f:
            f.write(digest(path))
    row=json.loads(path.read_bytes())
    if (any(row[k]!=v for k,v in identity.items()) or row["raw"]!=digest(raw)
            or digest(path)!=checksum.read_text() or len(row["cpu"])!=1
            or row["steps"]!=392*cfg["mesh"] or row["dt"]!=.5/cfg["mesh"]):
        raise ValueError("Changed stage identity or clock")
    return row,raw


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    mp=solver()
    mp.verbosity(0)
    for i,cfg in enumerate(cases()):
        row,_=stage(args.root,i,cfg,mp)
        print(i,cfg["mesh"],cfg["sign"],cfg["k"],row["seconds"],row["peak_KiB"],flush=True)
