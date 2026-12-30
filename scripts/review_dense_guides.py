"""Reconstruct the exported arrays from native double fields and test the registered spatial trace."""
import argparse
import gzip
import json
from pathlib import Path
import resource

import numpy as np

from scripts import dense_guide as d, check_large_guides as old

require, sha = d.require, d.digest
BASE = old.PLAN.with_name("meep-large.json.gz")


def profile(axes, ey):
    """Trilinear Ey at physical centres. ey is in exported z,y,x order."""
    out = []
    require(ey.shape == tuple(len(c) for c in axes[::-1]) and np.isfinite(ey).all(), "Shape or field")
    def bracket(x, u):
        k = np.searchsorted(x, u)
        require(0 < k < len(x) and x[k] > x[k-1], "Outside measured support")
        f = (u-x[k-1])/(x[k]-x[k-1])
        return [(k-1,1-f),(k,f)]
    x,y,z = axes
    locations = np.linspace(0., 2.5, 101)
    for s in locations:
        out.append(sum(float(ey[k,j,i])*a*b*c for i,a in bracket(x,s) for j,b in bracket(y,0.)
                       for k,c in bracket(z,0.)))
    # Independent sequential interpolation. Only the central two y/z samples
    # are required since the registered grids are even and symmetric.
    for u in (y,z):
        require(len(u)%2 == 0 and u[len(u)//2-1] < 0 < u[len(u)//2], "Wrong axis")
    lines = ey[len(z)//2-1:len(z)//2+1, len(y)//2-1:len(y)//2+1]
    ref = np.interp(locations, x, np.mean(lines.astype(float), axis=(0,1)))
    np.testing.assert_allclose(out, ref, rtol=1.e-11, atol=1.e-13)
    return np.array(out)


def relative(a,b):
    require(a.shape == b.shape == (101,) and np.isfinite([a,b]).all() and np.any(b), "Invalid comparison")
    trace = np.linalg.norm(b-a)/np.linalg.norm(b)
    square = abs(np.dot(a,a)/np.dot(b,b)-1)
    return dict(trace=float(trace), mean_square=float(square), passed=bool(max(trace,square)<=.05))


def controls():
    require(sha(BASE) == "168dc05332ede66dcafcdcd20dd720c10aba2f6dc312b32e47e8782ab70151ff",
            "Unregistered starter")
    earlier = json.loads(gzip.decompress(BASE.read_bytes()))
    cpu = old.control(Path("datasets/large-guides"), earlier["cases"][-1]["cpu"]["case"])
    require(cpu == earlier["cases"][-1]["cpu"] and cpu["steps"] == 1152, "Different 32 control")
    with np.load("datasets/large-guides/starter-cpu/arrays.npz") as a:
        traces = [profile([a[k+"_um"] for k in "xyz"], a["field"])]
    cases = []
    for r, case in d.CASES.items():
        folder = d.HOME/(case["name"]+"-cpu")
        data = d.read(case, "cpu")
        segments = np.asarray(data["timing"]["segments"])
        require(segments.shape == (6,2) and np.isfinite(segments).all() and np.all(segments > 0)
                and np.all(segments[:,1] >= segments[:,0]), "Missing CPU times")
        def source(k):
            return np.load(folder/(k+".npy"), mmap_mode="r")
        raw = np.stack([source(k).T for k in ("Ex","Ey","Ez")]).astype(np.float32)
        axes = [source(k) for k in "xyz"]
        traces.append(profile(axes, raw[1]))
        fingerprints, peak = old.m.inspect(dict(fields=raw, field=raw[1], epsilon=source("Dielectric").T.astype(np.float32),
                                    **{k+"_um":v for k,v in zip("xyz",axes,strict=True)}), [8*r,4*r,4*r])
        del raw
        cases.append(dict(case=case, record=data, steps=data["steps"], dt_fs=data["dt_fs"],
                          expected=fingerprints, downstream=peak, receipt=sha(folder/"record.json")))
    comparisons = {f"{a}-{b}": relative(traces[i],traces[j])
                   for i,a in enumerate((32,36,40)) for j,b in enumerate((32,36,40)) if i<j}
    return dict(cases=cases, mesh=comparisons, protocol=sha(d.PLAN), review=sha(Path(__file__)),
                at="Ey, exported single precision at 18 um/c, x=0:0.025:2.5 um, y=z=0. No alignment.",
                starter=cpu["receipt"], lines=[v.tolist() for v in traces])


def standalone():
    result = controls()
    for item in result["cases"]:
        case = item["case"]
        gpu = d.read(case, "gpu")
        d.compare(item["record"], gpu)
        path = d.HOME/(case["name"]+"-gpu")
        samples = path/"board.csv"
        require(sha(samples) == gpu["board_sha256"] and gpu["samples"] == len(samples.read_text().splitlines()),
                "Changed board record")
        item.update(gpu=gpu, standalone_receipt=sha(path/"record.json"))
    return result


def application(result):
    worker = old.WORKER
    ids = {row["gpu"]["timing"]["acquisition_id"] for row in result["cases"]}
    require(len(ids)==len(result["cases"]), "Repeated GPU acquisition")
    pins = dict(prior=sha(d.HOME/"standalone.json.gz"), comparison=sha(Path(old.__file__)),
                worker=sha(Path(old.m.slab.__file__)), trial=sha(Path(old.m.__file__)))
    cases = []
    implementation = None
    for cpu in result["cases"]:
        config = old.guide(cpu["case"])
        trials = []
        for n in (1,2):
            home = d.HOME/(cpu["case"]["name"]+"-app"+str(n))
            marker = home/"peak.json"
            fresh = not home.exists()
            r = old.m.trial(home, config, str(worker), dict(**pins, cpu=cpu["receipt"]))
            if fresh:
                old.m.write(marker, dict(kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                                         receipt=sha(home/"receipt.json")))
            peak = json.loads(marker.read_bytes())
            require(peak["receipt"] == sha(home/"receipt.json"), "Unbound memory evidence")
            baseline = int((home/"board.csv").read_text().splitlines()[0].split(",")[2])
            verdict = old.compare(cpu,r,baseline,peak["kib"])
            implementation = implementation or r["implementation_snapshot"]
            free = json.loads((home/"gpu/metadata.json").read_bytes())["free_mib"]
            ident = r["performance"]["acquisition_id"]
            require(ident and ident not in ids and d.env.capacity_ok(free)
                    and implementation==r["implementation_snapshot"], "Unverified implementation or GPU")
            ids.add(ident)
            trials.append(dict(**verdict, peak=sha(marker), free_mib=free, **{k:r[k] for k in
                ("backend","wall_s","performance","device","actual_device","peak_board_mib","board_sha256",
                 "samples","metadata_sha256","arrays_sha256","time_steps","actual_duration_fs","versions")}))
            print(home, verdict, flush=True)
        cases.append(dict(resolution=cpu["case"]["resolution"], trials=trials))
    return dict(**pins, cases=cases, implementation=implementation, passed=all(
        t["passed"] for c in cases for t in c["trials"]))


def save(path, data):
    encoded = gzip.compress(json.dumps(data, separators=(",",":"), sort_keys=True, allow_nan=False).encode(), mtime=0)
    if not path.exists():
        with path.open("xb") as f:
            f.write(encoded)
    require(path.read_bytes() == encoded, "Different replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu","standalone","application"))
    args = parser.parse_args()
    if args.mode == "application":
        source = d.HOME/"standalone.json.gz"
        summary = json.loads(gzip.decompress(source.read_bytes()))
        require(summary["protocol"]==sha(d.PLAN) and summary["review"]==sha(Path(__file__))
                and [row["case"] for row in summary["cases"]]==list(d.CASES.values()), "Changed baseline")
        for row in summary["cases"]:
            prefix = row["case"]["name"]
            for target, key in (("cpu","receipt"),("gpu","standalone_receipt")):
                require(sha(d.HOME/(prefix+"-"+target)/"record.json")==row[key], "Changed source")
            d.compare(row["record"],row["gpu"])
        app = application(summary)
        save(d.HOME/"application.json.gz", app)
        require(app["passed"], "Review candidate limits")
    else:
        data = controls() if args.mode=="cpu" else standalone()
        print(data["mesh"])
        save(d.HOME/(args.mode+".json.gz"), data)
