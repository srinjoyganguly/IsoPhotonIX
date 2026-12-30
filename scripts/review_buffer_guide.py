"""Score both the mesh change and lateral PML displacement before product trials."""
import argparse
import gzip
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from scripts import buffer_guide as w, fine_guide as fine
from scripts.review_fine_guide import rows, relative

d, check = w.d, w.check


def scores(narrow, wide):
    if set(narrow)!=set(wide) or set(wide)!={36,40,44}:
        raise ValueError("Need three matched meshes on both domains")
    def pair(a,b):
        if set(a)!=set(b) or set(a)!={"axis","1.0","1.5","2.0"}:
            raise ValueError("Missing signed transect")
        return {k: relative(a[k],b[k]) for k in sorted(a)}
    out = {f"mesh-{i}-{j}": pair(wide[i],wide[j]) for i,j in combinations(sorted(wide),2)}
    out.update({f"width-{r}":pair(narrow[r],wide[r]) for r in sorted(wide)})
    return out, all(row["passed"] for item in out.values() for row in item.values())


def lines(folder):
    def load(k):
        return np.load(folder/(k+".npy"), mmap_mode="r", allow_pickle=False)
    return rows([load(k) for k in "xyz"],load("Ey"))


def clock(gpu,r):
    t = gpu["timing"]
    check(t["platform"]=="gpu" and t["device"]=="cuda:0" and "NVIDIA" in t["device_kind"]
          and t["grid_shape"]==[8*r,9*r//2,4*r] and t["cells"]==144*r**3 and t["steps"]==36*r
          and t["spacing_um"]==1/r and t["pml_cells"]==3*r//4 and t["step_batches"]==1
          and 0<t["synchronized_step_seconds"]<=gpu["wall_s"]
          and math.isclose(t["simulated_time_fs"],18/.299792458,rel_tol=1e-13)
          and math.isclose(t["dt_seconds"],.5/r/.299792458*1e-15,rel_tol=1e-13)
          and gpu["backend"]["precision"]=="double" and gpu["backend"]["processes"]==1
          and t["acquisition_id"], "Invalid buffer GPU clock")
    return t["acquisition_id"]


def compare(cuda):
    cases = w.inputs()
    base = {**d.CASES, 44:fine.inputs()[44]}
    small = json.loads(gzip.decompress(Path("docs/verification/meep-dense-standalone.json.gz").read_bytes()))
    earlier = {row["case"]["resolution"]:row for row in small["cases"]}
    narrow, wide, data, seen = {}, {}, {}, {s["gpu"]["timing"]["acquisition_id"] for s in earlier.values()}
    for r,c in cases.items():
        rec = w.read(c,"cpu")
        original = d.read(base[r],"cpu")
        old, path = d.HOME/(base[r]["name"]+"-cpu"), w.HOME/(c["name"]+"-cpu")
        pin = d.digest(old/"record.json")
        if r in earlier:
            check(pin==earlier[r]["receipt"] and original==earlier[r]["record"], "Changed control")
        check(original["dt_fs"]==rec["dt_fs"] and original["steps"]==rec["steps"]==36*r
              and math.isclose(rec["dt_fs"]*rec["steps"],18/.299792458, rel_tol=1.e-13),
              "Different times")
        narrow[r],wide[r] = lines(old), lines(path)
        entry = data[r] = dict(cpu=rec, receipt=d.digest(path/"record.json"), original=pin)
        if cuda and r in w.NATIVE:
            gpu = w.read(c,"gpu")
            folder = w.HOME/(c["name"]+"-gpu")
            key = clock(gpu,r)
            check(key not in seen, "Repeated GPU acquisition")
            seen.add(key)
            for k in d.native.keys:
                a,b = [np.load(p/(k+".npy"), mmap_mode="r", allow_pickle=False) for p in (path,folder)]
                check(np.array_equal(a,b), "Different native "+k)
            entry.update(gpu=gpu, standalone=d.digest(folder/"record.json"))
    metrics,passed = scores(narrow,wide)
    return dict(plan=w.SHA, review=d.digest(Path(__file__)), cases=data, metrics=metrics, mesh_pass=passed,
                cuda_parity=True if cuda else None)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cuda", action="store_true")
    args=p.parse_args()
    report=compare(args.cuda)
    with args.output.open("xb") as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    for k,v in report["metrics"].items():
        print(k,max(row["trace"] for row in v.values()),max(row["mean_square"] for row in v.values()))
    print("Mesh",report["mesh_pass"],"CUDA",report["cuda_parity"])
