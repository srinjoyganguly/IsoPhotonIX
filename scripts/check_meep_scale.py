"""Standalone fixed-size research control. Run cpu, gpu, check in separate processes."""
from time import perf_counter

start = perf_counter()
import json
import math
import os
from pathlib import Path
import resource
import sys
from contextlib import nullcontext
from hashlib import sha256

if __name__=="__main__":
    for k in "OMP OPENBLAS MKL BLIS".split():
        os.environ[k+"_NUM_THREADS"] = "1"
import numpy as np

from backend.adapters.meep_adapter import _selection, _receipt, _Target
from backend.solver_environment import native_gpu_lock
from scripts.check_meep_cuda_slab import board_usage, digest
from scripts.gpu_timing import StageTiming

home = Path("datasets/native-volume/scale")
keys = "x y z Ex Ey Ez Hx Hy Hz Dielectric".split()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def inspect(path):
    result = {}
    for key in keys:
        a = np.load(path/(key+".npy"), mmap_mode="r")
        axis = len(key)==1
        require(a.dtype==np.float64 and a.shape==(160,)*(1 if axis else 3)
                and np.isfinite(a).all(), key)
        if axis:
            np.testing.assert_allclose(a, (np.arange(160)-79.5)/20, rtol=0, atol=1e-12)
        if key=="Ey":
            result["downstream"] = float(abs(a[80:]).max())
            require(result["downstream"]>1e-6, "dark output")
        result[key] = [sha256(a.tobytes()).hexdigest(), float(abs(a).max()), float(np.sqrt(np.mean(a*a)))]
    return result


def solve(target, path):
    import meep as mp
    require(mp.__version__=="1.37.0", "version")
    mp.verbosity(0)
    options, name = _selection(mp, target)
    timer = StageTiming(_Target(target, name))
    v = mp.Vector3
    cell = v(8,8,8)
    guide = [mp.Block(size=v(8,8,3.75), center=v(z=-2.125), material=mp.Medium(index=1.44)),
             mp.Block(size=v(8,.75,.5), material=mp.Medium(index=2))]

    def pulse(t):
        return -math.cos(2*math.pi*t/1.55)*min(1.,max(0.,t/6.2))

    source = mp.Source(mp.CustomSource(pulse,start_time=0,center_frequency=1/1.55),
                       component=mp.Ey, center=v(-2.75), size=v(0,.75,.5))
    sim = mp.Simulation(**options, cell_size=cell, geometry=guide, resolution=20,
                        Courant=.5, sources=[source], boundary_layers=[mp.PML(.75)])
    sim.init_sim()
    f = sim.fields
    g = f.gv
    shape = [g.nx(),g.ny(),g.nz()]
    require(f.backend_name()==options["backend"] and shape==[160]*3 and f.dt==.025
            and sim.timestep()==0, "native backend/grid")
    print(name, shape, f.dt, flush=True)
    timer.begin_steps()
    try:
        with timer.step():
            sim.run(until=18.)
            require(np.isfinite(sim.get_field_point(mp.Ey,v())), "point")
    finally:
        timer.end_steps()
    require(sim.timestep()==720 and abs(sim.meep_time()-18)<1e-12, "clock")
    timing = timer.report(shape=shape,steps=sim.timestep(),dt_seconds=f.dt/.299792458*1e-15,
                          spacing_um=.05,pml_cells=15)
    timing["compile_seconds"] = None
    volume = mp.Volume(center=v(),size=cell)
    for k in keys[3:]:
        np.save(path/k,sim.get_array(component=getattr(mp,k),vol=volume))
    for k,a in zip(keys[:3],sim.get_array_metadata(vol=volume)[:3],strict=True):
        np.save(path/k,a)
    placement = _receipt(sim,target=="gpu")
    return dict(performance=timing,actual=f.backend_name(),backend=placement,
                meep=[mp.__version__,digest(Path(mp._meep.__file__))],
                time=sim.meep_time(),arrays=inspect(path))


def read(target):
    path = home/target
    r = json.loads((path/"record.json").read_bytes())
    t = r["performance"]
    require(r["source"]==source and r["arrays"]==inspect(path) and t["steps"]==720
            and abs(r["time"]-18)<1e-12 and t["dt_seconds"]==.025/.299792458*1e-15
            and t["grid_shape"]==[160]*3 and t["platform"]==target
            and r["wall_s"]>t["synchronized_step_seconds"]>0, target)
    if target=="gpu":
        b = r["backend"]
        require(r["actual"]==b["name"]=="cuda" and not b["allow_cpu_fallback"]
                and b["backend_steps"]==720 and b["fallback_steps"]==0
                and t["cuda_event_elapsed_seconds"]>0 and digest(path/"board.csv")==r["board_sha256"], "GPU")
    else:
        require(r["actual"]=="cpu" and r["backend"]=={}, "CPU")
    return r


if __name__=="__main__":
    _, mode = sys.argv
    require(mode in ("cpu","gpu","check"), "target")
    source = [digest(Path(__file__)),digest(Path("docs/verification/meep-scale-protocol.json")),
              digest(Path(sys.executable)),np.__version__]
    if mode!="cpu":
        before = perf_counter()
        reference = read("cpu")
        start += perf_counter()-before
    if mode!="check":
        gpu = mode=="gpu"
        path = home/mode
        require(len(os.sched_getaffinity(0))==1 and Path(sys.prefix)==Path(".local/meep-cuda").absolute()
                and (gpu or os.getenv("CUDA_VISIBLE_DEVICES")==""), "worker")
        with native_gpu_lock() if gpu else nullcontext():
            free = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
            require(free>=8*2**20, "RAM")
            memory = dict(host_free_KiB=free)
            if gpu:
                from scripts.finite_metric_admission import free_gpu
                memory["gpu"] = free_gpu()
                require(memory["gpu"]["free_mib"]>=8192, "VRAM")
            path.mkdir(parents=True)
            with board_usage(path, mode) as board:
                r = solve(mode,path)
                r["wall_s"] = perf_counter()-start
            r.update(board,source=source,memory=memory,core=list(os.sched_getaffinity(0)),
                     peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            (path/"record.json").write_text(json.dumps(r,allow_nan=False))
    r = read("cpu" if mode=="cpu" else "gpu")
    print(r)
    if mode!="cpu":
        require(reference["meep"]==r["meep"] and reference["arrays"]==r["arrays"], "different Meep or arrays")
