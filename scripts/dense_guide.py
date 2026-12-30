"""Independent 3D Meep field controls for the denser fixed-size guide presets."""
from time import perf_counter

START = perf_counter()
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import tempfile

import numpy as np

from backend import solver_environment as env
from scripts import check_meep_scale as native

PLAN = Path("docs/verification/meep-dense-protocol.json")
HOME = Path("datasets/dense-guides")
CASES = {c["resolution"]: c for c in json.loads(PLAN.read_bytes())["cases"]}
require = native.require


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(json.dumps(data, allow_nan=False, sort_keys=True).encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def identity(case, target):
    import meep as mp
    return dict(case=case, target=target, protocol=digest(PLAN), script=digest(Path(__file__)),
                executable=digest(Path(sys.executable)), meep=mp.__version__,
                native=digest(Path(mp._meep.__file__)), numpy=np.__version__)


def solve_cpu(sim, path, key):
    marker = path/"restart.json"
    times, resumed = [], []
    block = key["case"]["steps"]//6
    previous = None
    if marker.exists():
        saved = json.loads(marker.read_bytes())
        times = saved["times"]
        resumed = saved["resumed"]
        require(saved["identity"] == key and 0 < len(times) <= 5, "Changed restart identity")
        previous = path/("state-"+str(len(times))+".h5")
        require(previous.is_file() and not previous.is_symlink() and digest(previous) == saved["sha256"],
                "Changed Meep checkpoint")
        sim.load_fields(str(previous))
        resumed.append(sim.timestep())
        require(sim.timestep() == block*len(times), "Changed restart clock")
    for j in range(len(times)+1, 7):
        begin = perf_counter()
        sim.run(until=lambda s: s.timestep() >= j*block)
        elapsed = perf_counter()-begin
        require(sim.timestep() == j*block, "Unexpected native time")
        if j < 6:
            state = path/f"state-{j}.h5"
            require(not state.exists(), "Unbound state retained for inspection")
            with tempfile.TemporaryDirectory(dir=path) as temp:
                p = Path(temp)/"fields.h5"
                sim.dump_fields(str(p))
                p.rename(state)
            checksum = digest(state)
        times.append([elapsed, perf_counter()-begin])
        if j < 6:
            atomic(marker, dict(times=times, resumed=resumed, sha256=checksum, identity=key))
            if previous is not None:
                previous.unlink()
            previous = state
        print(sim.timestep(), times[-1], flush=True)
    return dict(segments=times, resumed=resumed)


def inspect(path, r):
    results = {}
    for k in native.keys:
        a = np.load(path/(k+".npy"), mmap_mode="r")
        size = (8*r, 4*r, 4*r)
        if len(k) == 1:
            n = size["xyz".index(k)]
            size = (n,)
            np.testing.assert_allclose(a, (np.arange(n)+.5-n/2)/r, rtol=0, atol=1.e-12)
        require(a.dtype == np.float64 and a.shape == size and np.isfinite(a).all(), "Invalid "+k)
        results[k] = [sha256(np.ascontiguousarray(a)).hexdigest(), float(abs(a).max())]
        if k == "Ey":
            results["downstream"] = float(abs(a[4*r:]).max())
            require(results["downstream"] > 1.e-6, "Dark output")
    return results


def run(case, path, target, key):
    import meep as mp
    require(mp.__version__ == "1.37.0", "Different Meep release")
    mp.verbosity(0)
    gpu = target == "gpu"
    options, name = native._selection(mp, target)
    v = mp.Vector3
    r = case["resolution"]
    size = v(8,4,4)
    def drive(t):
        return -math.cos(2*math.pi*t/1.55)*min(1., max(0., t/6.2))
    sim = mp.Simulation(**options, resolution=r, cell_size=size, Courant=.5,
        boundary_layers=[mp.PML(.75)], geometry=[
            mp.Block(size=v(8,4,1.75), center=v(z=-1.125), material=mp.Medium(index=1.44)),
            mp.Block(size=v(8,.75,.5), material=mp.Medium(index=2))],
        sources=[mp.Source(mp.CustomSource(drive, start_time=0, center_frequency=1/1.55),
                           component=mp.Ey, center=v(-2.75), size=v(0,.75,.5))])
    sim.init_sim()
    f = sim.fields
    dims = [f.gv.nx(), f.gv.ny(), f.gv.nz()]
    require(dims == [8*r,4*r,4*r] and f.dt == .5/r and sim.timestep() == 0
            and f.backend_name() == options["backend"], "Grid, clock or backend")
    if gpu:
        timer = native.StageTiming(native._Target(target, name))
        timer.begin_steps()
        try:
            with timer.step():
                sim.run(until=60*.299792458)
                require(np.isfinite(sim.get_field_point(mp.Ey,v())), "Non-finite field")
        finally:
            timer.end_steps()
        timing = timer.report(shape=dims, steps=sim.timestep(), dt_seconds=f.dt/.299792458*1e-15,
                              spacing_um=1/r, pml_cells=3*r//4)
        timing["compile_seconds"] = None
    else:
        timing = solve_cpu(sim, path, key)
    require(sim.timestep() == case["steps"] and abs(sim.meep_time()-18) < 1.e-12, "Wrong time")
    volume = mp.Volume(center=v(), size=size)
    with tempfile.TemporaryDirectory(dir=path) as scratch:
        out = Path(scratch)
        for k in native.keys[3:]:
            np.save(out/k, sim.get_array(component=getattr(mp, k), vol=volume))
        for k, a in zip(native.keys[:3], sim.get_array_metadata(vol=volume)[:3], strict=True):
            np.save(out/k, a)
        arrays = inspect(out, r)
        for k in native.keys:
            dest = path/(k+".npy")
            raw = out/dest.name
            if dest.exists():
                require(not dest.is_symlink() and digest(raw) == digest(dest), "Different previous fields")
            else:
                raw.rename(dest)
    return dict(identity=key, arrays=arrays, timing=timing, device=name, actual=f.backend_name(),
                backend=native._receipt(sim, gpu), steps=sim.timestep(), dt_fs=f.dt/.299792458)


def read(case, target):
    path = HOME/(case["name"]+"-"+target)
    data = json.loads((path/"record.json").read_bytes())
    require(data["identity"] == identity(case, target) and data["arrays"] == inspect(path, case["resolution"])
            and data["steps"] == case["steps"], "Unverified data")
    if target == "cpu":
        require(data["actual"] == "cpu" and data["backend"] == {}, "Unexpected CPU placement")
    return data


def compare(cpu, gpu):
    b = gpu["backend"]
    require(cpu["arrays"] == gpu["arrays"] and cpu["dt_fs"] == gpu["dt_fs"]
            and cpu["steps"] == b["backend_steps"] == gpu["steps"]
            and gpu["actual"] == b["name"] == "cuda" and not b["allow_cpu_fallback"]
            and b["fallback_steps"] == 0 and b["downloads"] == b["uploads"] == 1
            and env.capacity_ok(gpu["free_mib"]) and gpu["samples"] >= 2
            and 0 < gpu["wall_s"] < 300 and 0 < gpu["peak_kib"] < 4096*1024
            and 0 < gpu["peak_board_mib"]-gpu["baseline_mib"] < 4096
            and 0 < gpu["timing"]["cuda_event_elapsed_seconds"] <= gpu["wall_s"], "CUDA parity or budget")


def acquire(case, target):
    gpu = target == "gpu"
    path = HOME/(case["name"]+"-"+target)
    out = path/"record.json"
    require(len(os.sched_getaffinity(0)) == 1 and Path(sys.prefix) == Path(".local/meep-cuda").absolute()
            and (gpu or os.getenv("CUDA_VISIBLE_DEVICES") == ""), "Unexpected worker")
    if gpu:
        cpu = read(case, "cpu")
    if not out.exists():
        key = identity(case, target)
        path.mkdir(exist_ok=not gpu, parents=True)
        with env.native_gpu_lock() if gpu else nullcontext():
            free = (env.check_cuda_capacity(path) if gpu else
                    dict(host=env.available_host_bytes()//2**20, disk=shutil.disk_usage(path).free//2**20))
            require(free["host"] >= 8192 and free["disk"] >= 4096, "Insufficient standalone capacity")
            with native.board_usage(path, target) as board:
                data = run(case, path, target, key)
            if gpu:
                board["baseline_mib"] = int((path/"board.csv").read_text().splitlines()[0].split(",")[2])
            data.update(board, free_mib=free, wall_s=perf_counter()-START, core=list(os.sched_getaffinity(0)),
                        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            atomic(out, data)
    result = read(case, target)
    if gpu:
        compare(cpu, result)
    else:
        marker = path/"restart.json"
        if marker.exists():
            saved = json.loads(marker.read_bytes())
            final = path/"state-5.h5"
            require(saved["identity"] == result["identity"] and not final.is_symlink()
                    and digest(final) == saved["sha256"], "Unexpected final checkpoint")
            final.unlink()
            marker.unlink()
    print(out, result["wall_s"], result["peak_kib"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("cpu", "gpu"))
    parser.add_argument("resolution", type=int, choices=CASES)
    args = parser.parse_args()
    acquire(CASES[args.resolution], args.target)
