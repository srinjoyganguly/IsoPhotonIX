"""Offline matched-clock Meep scale experiment. No application settings are changed."""
from time import perf_counter
START = perf_counter()

import argparse
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import tempfile

import numpy as np
from scripts import dense_guide as d

PLAN = Path("docs/verification/meep-fine-protocol.json")
SHA = "b1dfb9a757ef1557eb1d263f8ba5cb80f2402b50795f81f362bfe5e3cfd08c3c"
check = d.require


def inputs():
    check(d.digest(PLAN) == SHA, "Registered study changed")
    plan = json.loads(PLAN.read_bytes())
    check(all(d.digest(Path(k)) == v for k,v in plan["pins"].items()), "Different native controls")
    return {c["resolution"]:dict(c, experiment=SHA, runner=d.digest(Path(__file__))) for c in plan["cases"]}


def admit(free):
    for k,v in dict(host=12288, device=10240, disk=4096).items():
        check(type(free.get(k)) is int and free[k]>=v, "Insufficient "+k+" headroom")


def next_size(record):
    scale=(48/44)**3
    for value in (record["peak_kib"]/1024, record["peak_board_mib"]-record["baseline_mib"]):
        check(0 < value*scale < 4096, "48 forecast outside the native memory budget")


def verify(case):
    cpu = d.read(case, "cpu")
    gpu = d.read(case, "gpu")
    d.compare(cpu,gpu)
    admit(gpu["free_mib"])
    path = d.HOME/(case["name"]+"-gpu")
    log = path/"board.csv"
    rows = [[int(t.split(",")[i]) for i in (2,3)] for t in log.read_text().splitlines()]
    check(d.digest(log)==gpu["board_sha256"] and len(rows)==gpu["samples"]
          and rows[0][0]==gpu["baseline_mib"] and max(t[0] for t in rows)==gpu["peak_board_mib"],
          "Different memory observations")
    for k in d.native.keys:
        file = k+".npy"
        check(d.digest(path/file)==d.digest(d.HOME/(case["name"]+"-cpu")/file), "Different "+k)
    return gpu


def cuda(case, path):
    import meep as mp
    n = d.native
    mp.verbosity(0)
    options, name = n._selection(mp,"gpu")
    r = case["resolution"]
    v = mp.Vector3
    cell = v(8,4,4)
    def launch(t):
        return -math.cos(2*math.pi*t/1.55)*min(1.,max(0.,t/6.2))
    sim = mp.Simulation(**options, resolution=r, cell_size=cell, Courant=.5,
        boundary_layers=[mp.PML(.75)], geometry=[
            mp.Block(size=v(8,4,1.75), center=v(z=-1.125), material=mp.Medium(index=1.44)),
            mp.Block(size=v(8,.75,.5), material=mp.Medium(index=2))],
        sources=[mp.Source(mp.CustomSource(launch,start_time=0,center_frequency=1/1.55),
                           component=mp.Ey,center=v(-2.75),size=v(0,.75,.5))])
    sim.init_sim()
    f = sim.fields
    dims = [f.gv.nx(),f.gv.ny(),f.gv.nz()]
    check(mp.__version__=="1.37.0" and f.backend_name()==options["backend"]=="cuda"
          and dims==[8*r,4*r,4*r] and f.dt==.5/r and sim.timestep()==0, "Placement or grid")
    timer = n.StageTiming(n._Target("gpu",name))
    timer.begin_steps()
    try:
        with timer.step():
            sim.run(until=18.)
            check(np.isfinite(sim.get_field_point(mp.Ey,v())), "Field")
    finally:
        timer.end_steps()
    check(sim.timestep()==case["steps"] and abs(sim.meep_time()-18)<1.e-12, "Clock")
    timing = timer.report(shape=dims, steps=sim.timestep(), dt_seconds=f.dt/.299792458*1e-15,
                          spacing_um=1/r, pml_cells=3*r//4)
    timing["compile_seconds"] = None
    vol = mp.Volume(center=v(), size=cell)
    with tempfile.TemporaryDirectory(dir=path) as scratch:
        out=Path(scratch)
        for k in n.keys[3:]:
            np.save(out/k,sim.get_array(component=getattr(mp,k),vol=vol))
        for k,axis in zip(n.keys[:3],sim.get_array_metadata(vol=vol)[:3],strict=True):
            np.save(out/k,axis)
        arrays = d.inspect(out,r)
        for k in n.keys:
            (out/(k+".npy")).rename(path/(k+".npy"))
    return dict(identity=d.identity(case,"gpu"), arrays=arrays, timing=timing, device=name,
                actual=f.backend_name(), backend=n._receipt(sim,True), steps=sim.timestep(), dt_fs=f.dt/.299792458)


def acquire(r, target):
    cases = inputs()
    case = cases[r]
    check(len(os.sched_getaffinity(0))==1 and Path(sys.prefix)==Path(".local/meep-cuda").absolute(),
          "Require single-core locked interpreter")
    check(d.env.available_host_bytes()>=12288*2**20 and shutil.disk_usage(d.HOME).free>=4096*2**20,
          "Need host and disk reserve")
    path = d.HOME/(case["name"]+"-"+target)
    check(path.resolve()==path.absolute(), "Redirected output")
    if target=="cpu":
        d.acquire(case,target)
        return
    check(target=="gpu","Unknown target")
    d.read(case,"cpu")
    if r==48:
        next_size(verify(cases[44]))
    if not (path/"record.json").exists():
        with d.env.native_gpu_lock():
            free = d.env.check_cuda_capacity(d.HOME)
            admit(free)
            path.mkdir()
            with d.native.board_usage(path,target) as board:
                record=cuda(case,path)
            record.update(board, free_mib=free, baseline_mib=int((path/"board.csv").read_text().splitlines()[0].split(",")[2]),
                          core=list(os.sched_getaffinity(0)), peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          wall_s=perf_counter()-START)
            d.atomic(path/"record.json",record)
    result=verify(case)
    print(path,result["wall_s"],result["peak_kib"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",choices=("cpu","gpu"))
    p.add_argument("resolution",type=int,choices=(44,48))
    args=p.parse_args()
    acquire(args.resolution,args.target)
