"""Bilateral translated-step control using the original source, clocks and detectors."""
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

ROOT=Path("datasets/weak30")
OLD=Path("datasets/weak-port-window")
BASE=OLD/"third-meep-time-r32-w6"
EME=Path("datasets/vector-mode-eme/open-step/r24-p0.5")
DOC=Path("docs/verification")
PLAN=DOC/"vector-eme-weak30-protocol.json"
STEP=DOC/"vector-eme-third-meep-step-r32.json"
MATCH=DOC/"vector-eme-matched-third-r32.json"
LIB=Path(".local/meep-conda/lib/python3.11/site-packages/meep/_meep.so")


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p,r):
    with p.open("x") as f:
        json.dump(r,f,allow_nan=False,sort_keys=True)


def inputs():
    names="measure_third_meep_step measure_open_vector_step_meep measure_vector_step_meep measure_continuous_step check_third_meep_source compare_third_meep_step compare_vector_step_meep compare_open_vector_step analyze_third_meep_straight check_weak_admittance check_weak_transfer check_weak_poles outgoing_strip"
    files=[Path("scripts")/(n+".py") for n in names.split()]
    files += [Path("backend/open_vector_modes.py"),STEP,MATCH,EME/"arrays.npz"]
    files += [DOC/("vector-eme-"+k) for k in ["meep-step-protocol.json","weak-transfer.json.gz",
              "third-meep-source-refinement.json","third-meep-source-refinement-protocol.json",
              "third-meep-straight-460-r32.json","third-meep-straight-500-r32.json"]]
    return hashlib.sha256("".join(map(sha,files)).encode()).hexdigest()


class Paths:
    def __truediv__(self,name):
        _,a,b=name.split("-")
        return (BASE if a==b else ROOT)/name


def shift(width):
    return (1 if width==500 else -1)/64


def identity(width):
    if inputs()!=read(PLAN)["inputs"]:
        raise ValueError("Changed parent inputs")
    return dict(dx=shift(width),source=sha(__file__),plan=sha(PLAN),native=read(PLAN)["native"])


def chunks(sim):
    for obj in sim.dft_objects:
        if hasattr(obj,"E"):
            yield obj.E
            yield obj.H
        else:
            yield obj.chunks


def checkpoint(sim,folder,key):
    temp=folder/"partial.h5"
    sim.dump_fields(str(temp))
    dft=folder/"partial.npz"
    np.savez(dft,*(sim.get_dft_data(c) for c in chunks(sim)))
    marker=folder/"partial.json"
    save(marker,dict(key=key,step=sim.timestep(),field=sha(temp),dft=sha(dft)))
    for p in (temp,dft,marker):
        p.replace(folder/("latest"+p.suffix))
    print("Saved",sim.timestep(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)


def restore(mp,sim,folder,key):
    m=read(folder/"latest.json")
    h,d=folder/"latest.h5",folder/"latest.npz"
    if m["key"]!=key or m["field"]!=sha(h) or m["dft"]!=sha(d):
        raise ValueError("Changed checkpoint")
    sim.load_fields(str(h))
    if sim.timestep()!=m["step"]:
        raise ValueError("Incorrect restored time")
    with np.load(d) as data:
        for c,name in zip(chunks(sim),data.files,strict=True):
            a=data[name]
            if a.shape!=(mp._get_dft_data_size(c),) or a.dtype!=np.complex128:
                raise ValueError("Wrong DFT buffer")
            mp._load_dft_data(c,a)
            if not np.array_equal(a,sim.get_dft_data(c)):
                raise ValueError("Failed DFT restart")


def acquire(width,resume):
    import meep as mp
    import measure_third_meep_step as m
    from measure_vector_step_meep import CLAD,CORE
    from unittest.mock import patch
    tag=identity(width)
    cores=sorted(os.sched_getaffinity(0))
    if (len(cores)!=1 or os.environ.get("CUDA_VISIBLE_DEVICES")!="" or mp.is_single_precision()
        or mp.__version__!="1.35.0" or mp.count_processors()!=1 or sha(mp._meep.__file__)!=tag["native"]):
        raise ValueError("Use pinned serial CPU Meep")
    a,b=width,960-width
    target=Paths()/f"THIRD-{a}-{b}"
    folder=ROOT/f"restart-{a}"
    if not resume:
        folder.mkdir()
    elif (target/"receipt.json").exists():
        raise FileExistsError(target)
    src=OLD/"source-factorial"
    old=read(STEP)
    for row in old["meep"]:
        i,j=row["widths_nm"]
        p=BASE/f"THIRD-{i}-{j}"
        if sha(p/"receipt.json")!=row["receipt_sha256"]:
            raise ValueError(p)
        cfg=m.verified(p)["configuration"]
        for w in (i,j):
            if sha(m.launch_file(src,w,32,6.,True))!=cfg["source_identities"][str(w)]:
                raise ValueError(w)
        if i==a and j==b:
            expected=cfg

    def shifted(_,widths):
        si,ox=mp.Medium(epsilon=CORE),mp.Medium(epsilon=CLAD)
        def solid(p):
            w=widths[int(p.x>=tag["dx"])]
            return si if abs(p.z)<=.11 and abs(p.y)<=w/2 else ox
        solid.do_averaging=True
        return dict(geometry=[mp.Block(size=mp.Vector3(mp.inf,.75,.5),material=solid)],
                    subpixel_tol=1e-5,subpixel_maxeval=10000)

    class Run(mp.Simulation):
        def run(self,**kw):
            if "until_after_sources" not in kw:
                return super().run(**kw)
            if resume:
                restore(mp,self,folder,tag)
            start=self.timestep()
            def tick(s):
                if s.timestep()>start and s.timestep()%1024==0:
                    checkpoint(s,folder,tag)
            return super().run(tick,**kw)

    mp.verbosity(0)
    t=time.monotonic()
    save(folder/f"launch-{time.time_ns()}.json",dict(key=tag,cores=cores,resume=resume))
    with patch.object(m,"representation",shifted),patch.object(mp,"Simulation",Run):
        m.acquire(Paths(),src,(a,b),mesh=32,refined=True)
    stage=m.verified(target)
    if stage["configuration"]!=expected or stage["actual_steps"]!=6197:
        raise ValueError("Different step inputs")
    save(target/"shift.json",dict(key=tag,receipt=sha(target/"receipt.json"),resume=resume,
         peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,seconds=time.monotonic()-t))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width",type=int,choices=(500,460))
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    acquire(args.width,args.resume)
