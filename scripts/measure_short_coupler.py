"""Capture a blind four-aperture column. Modal projection is a separate step."""
import argparse
from copy import deepcopy
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from scripts import calibrate_multiport as native
from scripts.measure_circuit_bloch import digest

PLAN = Path("docs/verification/circuit-junction-length-protocol.json")
BASE = Path("datasets/cascaded-four-port")
LEAD = PLAN.with_name("hierarchy-travelling-phase.json")


def inputs():
    spec = json.loads(PLAN.read_bytes())
    for name,expected in spec["sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError("Control changed "+name)
    return spec


def short(model):
    shifted = deepcopy(model)
    points = set()
    for polygon in shifted["polygons"]:
        for v in polygon:
            if abs(v[0]) < model["straight_extent"]:
                v[0] -= np.sign(v[0])*.75
            points.add(tuple(np.rint(1000*np.array(v))))
        x,y = np.array(polygon).T
        area = abs(x@np.roll(y,1)-y@np.roll(x,1))/2
        if abs(area-8.25)>1e-11 or min(abs(x))!=.25:
            raise ValueError("Incorrect rail area or interaction length")
    if (points!={(-x,y) for x,y in points} or points!={(x,-y) for x,y in points}
            or {abs(y) for x,y in points if abs(x)==250}!={62,562}):
        raise ValueError("Broken mirror or central gap")
    if native.straight_polygon(model,0)!=native.straight_polygon(shifted,0):
        raise ValueError("Reference geometry changed")
    return shifted


def control(mesh):
    folder = BASE/f"r{mesh}-n1"
    cfg = json.loads((folder/"config.json").read_bytes())
    code = "\n".join(inspect.getsource(f) for f in (native.build_simulation,native.run_until_settled,
                      native.project,native.measure_column,native.matrix_diagnostics))
    if (sha256(code.encode()).hexdigest()!=cfg["numerical_sha256"] or cfg["resolution"]!=mesh
            or cfg["input_ports"][0]!="left_lower" or cfg["phase_convention_version"]!=2):
        raise ValueError("Prior numerical implementation differs")
    ref = folder/"left_lower-reference.npz"
    key = sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    info = native.read_checkpoint(ref.with_suffix(".json"),ref,key+"/left_lower")
    if not info["reference"]["settled"]:
        raise ValueError("Unsettled incident reference")
    return cfg,ref


def solver():
    required = dict(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MEEP_BACKEND="cpu")
    if len(os.sched_getaffinity(0))!=1 or any(os.getenv(k)!=v for k,v in required.items()):
        raise RuntimeError("Use one CPU lane with one thread and CUDA hidden")
    import meep as mp
    if (mp.__version__!="1.35.0" or np.__version__!="2.4.6"
            or mp.count_processors()!=1 or mp.is_single_precision()):
        raise RuntimeError("Require registered serial double precision Meep")
    return mp


def identity(mesh):
    cfg,ref = control(mesh)
    return dict(protocol=digest(PLAN), worker=digest(Path(__file__)), reference=digest(ref),
                mesh=mesh, model=short(cfg["model"]), target="CPU", version=cfg["version"])


def checked(folder,mesh):
    row = json.loads((folder/"fields.json").read_bytes())
    if (any(row[k]!=v for k,v in identity(mesh).items()) or len(row["affinity"])!=1
            or row["raw"]!=digest(folder/"fields.npz")
            or digest(folder/"fields.json")!=(folder/"fields.sha256").read_text()):
        raise ValueError("Direct field checkpoint changed")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mesh",type=int,choices=inputs()["meshes"])
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    folder=a.root/f"r{a.mesh}"
    if a.resume and folder.exists():
        checked(folder,a.mesh)
        return
    folder.mkdir()
    mp=solver()
    mp.verbosity(1)
    from meep.simulation import FluxData
    info=identity(a.mesh)
    cfg,ref=control(a.mesh)
    print("Starting changed coupler",a.mesh,info["worker"],flush=True)
    start=perf_counter()
    sim,mon=native.build_simulation(mp,info["model"],0,a.mesh,False)
    with np.load(ref) as r:
        sim.load_minus_flux_data(mon[0],FluxData(E=r["E"],H=r["H"]))
    device=native.run_until_settled(mp,sim,mon,info["model"],cfg["max_after_source_time"],cfg["minimum_ringdown"])
    raw={}
    for i,monitor in mon.items():
        d=sim.get_flux_data(monitor)
        raw[f"E{i}"],raw[f"H{i}"]=d.E,d.H
    raw["frequencies"]=mp.get_flux_freqs(mon[0])
    native.atomic_archive(folder/"fields.npz",**raw)
    info.update(device=device,raw=digest(folder/"fields.npz"),affinity=sorted(os.sched_getaffinity(0)),
                seconds=perf_counter()-start,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    native.atomic_json(folder/"fields.json",info)
    (folder/"fields.sha256").write_text(digest(folder/"fields.json"))
    checked(folder,a.mesh)
    print("Recorded",device["steps"],device["settled"],info["seconds"],info["peak_KiB"],flush=True)
    sim.reset_meep()


if __name__=="__main__":
    main()
