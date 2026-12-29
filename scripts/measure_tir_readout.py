"""Discriminate Meep scalar interpolation from its actual Ez constitutive update."""
import argparse
from itertools import product
import json
import os
from pathlib import Path
import resource
import time

import meep as mp
import numpy as np

from scripts import measure_tir_rotation as old

PLAN = old.DOC/"tir-readout-protocol.json"
DIAG = (2.56, 3.61, old.HIGH**2)
DIST = (.5, .625, .875, 1., 1.5)
POSES = ("x++", "y--")


def diagonal(pose, m, eps, pml, case):
    axis = "xy".index(pose[0])
    sign, bloch = [1 if s=="+" else -1 for s in pose[1:]]

    def point(n, t):
        return mp.Vector3(n,t) if axis==mp.X else mp.Vector3(t,n)

    geometry, sources = [], []
    if case:
        if case != "reference":
            length, z = (5-.115, sign*(5+.115)/2) if case=="TIR" else (.23, 0)
            extent = point(length, mp.inf)
            extent.z = mp.inf
            geometry.append(mp.Block(center=point(z,0), size=extent, material=mp.Medium()))
        sources.append(mp.Source(mp.GaussianSource(1/old.WAVE, fwidth=.2/old.WAVE, cutoff=4),
            component=mp.Ez, center=point(-sign*2.35,0), size=point(0,old.PERIOD),
            amp_func=lambda p: np.exp(1j*bloch*old.BETA*p[1-axis])))
    sim = mp.Simulation(cell_size=point(8,old.PERIOD), dimensions=2, resolution=m, geometry=geometry,
        boundary_layers=[mp.PML(.8,direction=axis)] if pml else [], sources=sources,
        k_point=point(0,bloch*old.BETA/(2*np.pi)), ensure_periodicity=False,
        default_material=mp.Medium(epsilon_diag=mp.Vector3(*eps)), Courant=.5, force_complex_fields=True)
    for face in (mp.Low,mp.High):
        sim.set_boundary(face,axis,mp.Metallic)
    return sim, point, axis, sign, bloch


def probes(axis):
    readings = []
    for eps,m,pml,bloch in product(((2.89,)*3,DIAG), (50,70), (False,True), "+-"):
        sim, point, _, _, _ = diagonal(axis+"+"+bloch,m,eps,pml,None)
        sim.init_sim()
        for edge,d in product((-1,1),DIST):
            x = point(edge*(4-d/m),0)
            inv = [sim.fields.get_chi1inv(c,i,mp.vec(x.x,x.y))
                   for i,c in enumerate((mp.Ex,mp.Ey,mp.Ez))]
            readings.append([*eps,m,pml,1 if bloch=="+" else -1,edge,d,*inv,sim.get_epsilon_point(x)])
        sim.reset_meep()
    return np.array(readings)


def acquire(pose, m, case):
    sim,point,axis,sign,bloch = diagonal(pose,m,DIAG,True,case)
    h,factor = (mp.Hy,-sign) if axis==mp.X else (mp.Hx,sign)
    field,flux = [],[]
    for d in old.PLANES:
        p,s = point(sign*d,0),point(0,old.PERIOD)
        field.append(sim.add_dft_fields([mp.Ez,h],1/old.WAVE,0,1,center=p,size=s,yee_grid=False))
        flux.append(sim.add_flux(1/old.WAVE,0,1,mp.FluxRegion(center=p,size=s,direction=axis)))
    sim.init_sim()
    data = old.bulk(sim,case,axis,sign,m,point)
    windows = []
    for i,kw in enumerate((dict(until_after_sources=45),dict(until=40))):
        sim.run(**kw)
        windows.append([int(sim.fields.t),sim.meep_time()])
        for j,plane in enumerate(field):
            coords = sim.get_array_metadata(dft_cell=plane)
            probes = (bloch*coords[1-axis],sign*coords[axis],coords[3],
                      sim.get_dft_array(plane,mp.Ez,0),factor*sim.get_dft_array(plane,h,0))
            for key,value in zip("xywEH",probes,strict=True):
                data[f"window{i}_plane{j}_{key}"] = np.asarray(value).ravel()
        data[f"window{i}_flux"] = sign*np.array([mp.get_fluxes(f)[0] for f in flux])
    dt = sim.fields.dt
    sim.reset_meep()
    bulk = 3/sum(1/e for e in DIAG)
    expected = np.where(old.dielectric(case,data["centers"])==1,1.,bulk)
    return data,dict(actual_dt_um_c=dt,windows=windows,
        maximum_bulk_epsilon_error=float(max(abs(data["epsilon"]-expected))))


def identity(pose, m, case):
    return dict(case=case,resolution=m,pose=pose,meep=mp.__version__,protocol_sha256=old.sha(old.PROTOCOL),
        acquisition=old.sha(Path(__file__)),setup=old.sha(Path(old.__file__)),plan=old.sha(PLAN))


def stage(root,pose,m,case,verify=False):
    folder = root/pose/f"{case}-{m}"
    path,raw = folder/"metadata.json",folder/"arrays.npz"
    info = identity(pose,m,case)
    if verify or path.exists():
        row = json.loads(path.read_bytes())
        if any(row[k]!=v for k,v in info.items()) or row["sha256"]!=old.sha(raw):
            raise ValueError("Different acquisition.")
        return row
    folder.mkdir(parents=True,exist_ok=True)
    if raw.exists():
        raise FileExistsError(raw)
    start = time.monotonic()
    data,extra = acquire(pose,m,case) if m else (dict(probes=probes(pose[0])),{})
    if any(not v.size or not np.isfinite(v).all() for v in data.values()):
        raise ValueError("Missing or non-finite data.")
    info.update(extra,cpu_wall_s=time.monotonic()-start,peak_KiB=resource.getrusage(0).ru_maxrss)
    with raw.open("xb") as out:
        np.savez_compressed(out,**data)
    info.update(sha256=old.sha(raw))
    with path.open("x") as out:
        json.dump(info,out,allow_nan=False)
    print(pose,m,case,info["cpu_wall_s"],info["peak_KiB"],flush=True)
    return info


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("pose",choices=POSES)
    a = p.parse_args()
    if (len(os.sched_getaffinity(0))!=1 or mp.__version__!="1.35.0"
            or mp.count_processors()!=1 or mp.is_single_precision() or os.getenv("MEEP_BACKEND","cpu")!="cpu"):
        raise ValueError("Use single-core double precision CPU Meep 1.35.0.")
    mp.verbosity(0)
    stage(a.root,a.pose,0,"edges")
    for mesh,kind in product((40,80),old.KINDS):
        stage(a.root,a.pose,mesh,kind)
