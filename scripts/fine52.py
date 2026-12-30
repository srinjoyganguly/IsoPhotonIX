"""Standalone extension of the matched-clock study. No application admission."""
import argparse
import gzip
import json
import os
from pathlib import Path
import resource
import shutil
import sys
from time import perf_counter

import numpy as np
from scripts import fine_guide as s, review_fine_guide as review

d, check = s.d, s.check
PLAN = Path("docs/verification/meep-52-protocol.json")
BASE = PLAN.with_name("meep-fine.json.gz")
SHA = "b4e9bf66a296575b85eba4a43e4c0266e86033e13750a767b96ced6b2bfef4f3"


def case():
    check(d.digest(PLAN) == SHA, "Different preregistration")
    p = json.loads(PLAN.read_bytes())
    check(d.digest(Path(s.__file__)) == p["runner"] and d.digest(Path(review.__file__)) == p["review"]
          and d.digest(BASE) == p["parent"], "Different baseline")
    s.inputs()
    return dict(p["case"], experiment=SHA, runner=d.digest(Path(__file__)))


def prior():
    last = s.verify(s.inputs()[48])
    check(last == json.loads(gzip.decompress(BASE.read_bytes()))["cases"]["48"]["gpu"],
          "Changed r48 receipt")
    for m in (last["peak_kib"]/1024, last["peak_board_mib"] - last["baseline_mib"]):
        check(0 < m*(52/48)**3 < 4096, "Forecast outside memory bounds")
    return last


def baseline_matches(parent):
    # JSON object keys are strings. Reject duplicate or unexpected meshes.
    return (set(parent["cases"]) == {44, 48}
            and json.loads(json.dumps(parent, allow_nan=False)) == json.loads(gzip.decompress(BASE.read_bytes())))


def cpu_control(c):
    row = d.read(c, "cpu")
    blocks = np.array(row["timing"]["segments"])
    check(blocks.shape == (6,2) and np.isfinite(blocks).all() and (blocks>0).all()
          and (blocks[:,1]>=blocks[:,0]).all() and abs(row["steps"]*row["dt_fs"]-18/.299792458)<1e-11
          and row["free_mib"]["host"]>=12288 and row["free_mib"]["disk"]>=4096
          and len(row["core"])==1 and 0<row["peak_kib"]<4096*1024, "CPU intervals, clock or memory")
    return row


def acquire(c, target):
    check(len(os.sched_getaffinity(0)) == 1 and Path(sys.prefix) == Path(".local/meep-cuda").absolute()
          and d.env.available_host_bytes() >= 12288*2**20 and shutil.disk_usage(d.HOME).free >= 4096*2**20,
          "Worker or memory")
    path = d.HOME/(c["name"]+"-"+target)
    check(path.resolve() == path.absolute(), "Redirected output")
    if target == "cpu":
        d.acquire(c, target)
        return
    check(target == "gpu", "Unknown target")
    cpu_control(c)
    prior()
    if not (path/"record.json").exists():
        with d.env.native_gpu_lock():
            free = d.env.check_cuda_capacity(d.HOME)
            s.admit(free)
            path.mkdir()
            with d.native.board_usage(path, target) as board:
                row = s.cuda(c, path)
            row.update(board, free_mib=free, core=list(os.sched_getaffinity(0)),
                       baseline_mib=int((path/"board.csv").read_text().splitlines()[0].split(",")[2]),
                       peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, wall_s=perf_counter()-s.START)
            d.atomic(path/"record.json", row)
    print(s.verify(c)["wall_s"])


def evaluate(c, output):
    prior()
    parent = review.evaluate(True)
    check(baseline_matches(parent), "Baseline replay failed")
    gpu = s.verify(c)
    uid = review.gpu_clock(gpu, 52)
    earlier = json.loads(gzip.decompress(review.BASE.read_bytes()))["cases"][-1]
    check(all(uid != row["gpu"]["timing"]["acquisition_id"] for row in [earlier,*parent["cases"].values()]),
          "Different acquisitions required")
    cpu = cpu_control(c)
    def lines(config):
        root = d.HOME/(config["name"]+"-cpu")
        *axes, ey = [np.load(root/(a+".npy"), allow_pickle=False, mmap_mode="r") for a in ("x","y","z","Ey")]
        return review.rows(axes, ey)
    final = lines(c)
    mesh = {r:{k:review.relative(a, final[k]) for k,a in lines(conf).items()}
            for r,conf in {40:d.CASES[40], **s.inputs()}.items()}
    passed = all(v["passed"] for group in mesh.values() for v in group.values())
    result = dict(cpu=cpu, gpu=gpu, parent=d.digest(BASE), mesh=mesh, mesh_pass=passed)
    with output.open("xb") as f:
        f.write(gzip.compress(json.dumps(result,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    print(passed, mesh)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("cpu","gpu","review"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.target == "review":
        evaluate(case(), args.output)
    else:
        acquire(case(), args.target)
