"""Native Meep controls for a guide with 250 nm more oxide/air margin per side."""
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

PLAN = Path("docs/verification/meep-buffer-protocol.json")
SHA = "5c93ff677064bbd9b4c72c58991ffc2a6557d41f40298fea591feee65fc97b9c"
check = d.require
HOME = d.HOME/"buffer"
NATIVE = {36: 10000, 40: 12530}


def inputs():
    check(d.digest(PLAN) == SHA, "Unexpected buffer protocol")
    plan = json.loads(PLAN.read_bytes())
    check(all(d.digest(Path(k)) == v for k,v in plan["pins"].items()), "Unexpected worker")
    return {c["resolution"]: dict(c, plan=SHA, implementation=d.digest(Path(__file__)))
            for c in plan["cases"]}


def inspect(path, r):
    out = {}
    dims = (8*r, 9*r//2, 4*r)
    for k in d.native.keys:
        a = np.load(path/(k+".npy"), mmap_mode="r", allow_pickle=False)
        shape = dims
        if len(k) == 1:
            shape = (dims["xyz".index(k)],)
            n, = shape
            np.testing.assert_allclose(a, (np.arange(n)+.5-n/2)/r, rtol=0, atol=1e-12)
        check(a.dtype == np.float64 and a.shape == shape and np.isfinite(a).all(), "Wrong "+k)
        out[k] = [d.digest(path/(k+".npy")), float(abs(a).max())]
        if k == "Ey":
            out["downstream"] = float(abs(a[4*r:]).max())
            check(out["downstream"] > 1e-6, "Dark output")
    return out


def read(c, target):
    path = HOME/(c["name"]+"-"+target)
    rec = json.loads((path/"record.json").read_bytes())
    r = c["resolution"]
    check(rec["identity"] == d.identity(c, target) and rec["arrays"] == inspect(path,r)
          and rec["steps"] == c["steps"] and rec["dt_fs"] == .5/r/.299792458
          and rec["free_mib"]["host"] >= 12288 and rec["free_mib"]["disk"] >= 4096,
          "Changed arrays, admission or identity")
    if target == "cpu":
        t = np.array(rec["timing"]["segments"])
        check(rec["actual"] == "cpu" and not rec["backend"] and t.shape == (6,2)
              and np.isfinite(t).all() and (t>0).all() and (t[:,1]>=t[:,0]).all(), "Invalid CPU record")
    else:
        log = path/"board.csv"
        a = [int(row.split(",")[2]) for row in log.read_text().splitlines()]
        check(rec["free_mib"]["device"] >= NATIVE[r] and rec["board_sha256"] == d.digest(log)
              and len(a) == rec["samples"] and max(a) == rec["peak_board_mib"]
              and a[0] == rec["baseline_mib"], "Inconsistent board telemetry")
        d.compare(read(c,"cpu"),rec)
    return rec


def solve(path, key, target, c):
    import meep as mp
    n, r = d.native, c["resolution"]
    mp.verbosity(0)
    options, name = n._selection(mp, target)
    v = mp.Vector3
    cell = v(*c["size"])
    def drive(t):
        return -math.cos(2*math.pi*t/1.55)*min(1., max(0., t/6.2))
    sim = mp.Simulation(**options, resolution=r, cell_size=cell, Courant=.5,
        boundary_layers=[mp.PML(.75)], geometry=[
            mp.Block(size=v(8,4.5,1.75), center=v(z=-1.125), material=mp.Medium(index=1.44)),
            mp.Block(size=v(8,.75,.5), material=mp.Medium(index=2))],
        sources=[mp.Source(mp.CustomSource(drive, start_time=0, center_frequency=1/1.55),
                           component=mp.Ey, center=v(-2.75), size=v(0,.75,.5))])
    sim.init_sim()
    f = sim.fields
    dims = [f.gv.nx(), f.gv.ny(), f.gv.nz()]
    check(mp.__version__ == "1.37.0" and dims == [8*r,9*r//2,4*r] and f.dt == .5/r and sim.timestep() == 0
          and f.backend_name() == options["backend"], "Grid, clock or backend")
    gpu = target == "gpu"
    if gpu:
        timer = n.StageTiming(n._Target(target, name))
        timer.begin_steps()
        try:
            with timer.step():
                sim.run(until=60*.299792458)
                check(np.isfinite(sim.get_field_point(mp.Ey,v())), "Non-finite field")
        finally:
            timer.end_steps()
        timing = timer.report(shape=dims, steps=sim.timestep(), dt_seconds=f.dt/.299792458*1e-15,
                              spacing_um=1/r, pml_cells=3*r//4)
        timing["compile_seconds"] = None
    else:
        timing = d.solve_cpu(sim, path, key)
    check(sim.timestep()==c["steps"] and abs(sim.meep_time()-18)<1e-12, "Clock")
    vol = mp.Volume(center=v(), size=cell)
    with tempfile.TemporaryDirectory(dir=path) as scratch:
        out = Path(scratch)
        for k in n.keys[3:]:
            np.save(out/k, sim.get_array(component=getattr(mp,k),vol=vol))
        for k,axis in zip(n.keys[:3],sim.get_array_metadata(vol=vol)[:3],strict=True):
            np.save(out/k,axis)
        arrays = inspect(out,r)
        for k in n.keys:
            dest = path/(k+".npy")
            if dest.exists():
                check(not dest.is_symlink() and d.digest(dest)==arrays[k][0], "Previous field differs")
            else:
                (out/dest.name).rename(dest)
    return dict(identity=key, arrays=arrays, timing=timing, device=name, actual=f.backend_name(),
                backend=n._receipt(sim,gpu), steps=sim.timestep(), dt_fs=f.dt/.299792458)


def acquire(r, target):
    cases = inputs()
    c = cases[r]
    gpu = target == "gpu"
    check(target in ("gpu","cpu") and (r in NATIVE if gpu else os.getenv("CUDA_VISIBLE_DEVICES")=="")
          and len(os.sched_getaffinity(0)) == 1 and Path(sys.prefix)==Path(".local/meep-cuda").absolute(),
          "Unexpected worker or target")
    path = HOME/(c["name"]+"-"+target)
    check(path.resolve()==path.absolute(), "Redirected output")
    if gpu:
        from scripts.review_buffer_guide import compare
        check(compare(False)["mesh_pass"], "CPU gate failed")
        if r==40:
            read(cases[36],"gpu")
    if not (path/"record.json").exists():
        key = d.identity(c,target)
        with d.env.native_gpu_lock() if gpu else d.nullcontext():
            free = (d.env.check_cuda_capacity(d.HOME) if gpu else
                    dict(host=d.env.available_host_bytes()//2**20, disk=shutil.disk_usage(d.HOME).free//2**20))
            check(free["host"]>=12288 and free["disk"]>=4096 and (not gpu or free["device"]>=NATIVE[r]),
                  "Buffer guide capacity")
            path.mkdir(parents=True,exist_ok=not gpu)
            with d.native.board_usage(path,target) as board:
                result = solve(path,key,target,c)
            if gpu:
                board["baseline_mib"] = int((path/"board.csv").read_text().splitlines()[0].split(",")[2])
            result.update(board, free_mib=free, wall_s=perf_counter()-START, core=list(os.sched_getaffinity(0)),
                          peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            d.atomic(path/"record.json",result)
    result = read(c,target)
    marker = path/"restart.json"
    if not gpu and marker.exists():
        saved = json.loads(marker.read_bytes())
        last = path/"state-5.h5"
        check(saved["identity"] == result["identity"] and not last.is_symlink()
              and d.digest(last)==saved["sha256"], "Unexpected final checkpoint")
        last.unlink()
        marker.unlink()
    print(path,result["wall_s"],result["peak_kib"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=("cpu","gpu"))
    p.add_argument("resolution", type=int, choices=(36,40,44))
    a=p.parse_args()
    acquire(a.resolution,a.target)
