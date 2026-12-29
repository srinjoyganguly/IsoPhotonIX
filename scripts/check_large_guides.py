"""Registered comparisons of application CUDA volumes with direct CPU controls."""
import argparse
import gzip
import json
import math
from pathlib import Path
import resource

import numpy as np

from scripts import check_meep_volume as m, large_guide_reference as ref

sha = m.slab.digest
PLAN = ref.PLAN
WORKER = Path(".local/meep-cuda/bin/python").absolute()


def guide(case):
    x,y,z = case["size"]
    config = dict(m.example3d().model_dump(),device="gpu",solver="meep",duration_fs=60.,
                  resolution=case["resolution"],pml_um=case["pml"])
    g = config["geometry"]
    g["domain"] = dict(x=x,y=y,z=z)
    substrate,core = g["objects"]
    substrate.update(size=dict(x=x,y=y,z=z/2-.25))
    substrate["position"]["z"] = -z/4-.125
    core["size"]["x"] = x
    return m.parse_study(config).model_dump()


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def control(folder,case):
    path = folder/(case["name"]+"-cpu")
    r = json.loads((path/"record.json").read_bytes())
    binary, = WORKER.parent.parent.glob("lib/python*/site-packages/meep/_meep.so")
    require(r["case"]==case and r["device"]=="cpu" and r["steps"]==case["steps"]
            and r["protocol"]==sha(PLAN) and r["driver"]==sha(Path(ref.__file__))
            and r["version"]=="1.37.0" and r["worker"]==sha(binary)
            and r["arrays"]==sha(path/"arrays.npz"), "Changed independent control")
    with np.load(path/"arrays.npz") as data:
        a,peak = m.inspect(dict(data),[n*case["resolution"] for n in case["size"]])
    return dict(**r,expected=a,downstream=peak,receipt=sha(path/"record.json"))


def compare(cpu,rec,base,peak_rss):
    case = cpu["case"]
    source = rec["source"]
    require(source["component"]=="Ey" and source["startup_periods"]==4 and source["amplitude"]==1
            and source["wavelength_um"]==1.55 and source["width_um"]==.75 and source["height_um"]==.5
            and source["x_um"]==-case["size"][0]/2+case["pml"]+.5 and source["y_um"]==source["z_um"]==0
            and rec["time_steps"]==cpu["steps"] and math.isclose(rec["time_step_fs"],cpu["dt_fs"],rel_tol=1e-12),
            "Different source or clock")
    stats = rec["backend"]
    require(stats["uploads"]==stats["downloads"]==1 and stats["backend_steps"]==cpu["steps"]
            and stats["fallback_steps"]==0 and stats["allow_cpu_fallback"] is False,"Transfer or placement")
    exact = {k:rec["arrays"][k]==cpu["expected"][k] for k in m.KEYS}
    delta = rec["peak_board_mib"]-base
    passed = (all(exact.values()) and 0<rec["wall_s"]<300 and 0<delta<4096 and 0<peak_rss<4096*1024
              and rec["samples"]>=2 and rec["downstream_max_Ey"]==cpu["downstream"])
    return dict(exact=exact,passed=passed,board_delta_mib=delta,child_high_water_kib=peak_rss)


def acquire(folder):
    identity = dict(protocol=sha(PLAN),worker=sha(Path(m.slab.__file__)),trial=sha(Path(m.__file__)),
                    script=sha(Path(__file__)))
    results = []
    implementation = None
    for case in json.loads(PLAN.read_bytes())["cases"]:
        cpu = control(folder,case)
        config = guide(case)
        runs = []
        for index in (1,2):
            home = folder/f"{case['name']}-{index}"
            mark = home/"peak.json"
            fresh = not home.exists()
            rec = m.trial(home,config,str(WORKER),dict(**identity,cpu=cpu["receipt"]))
            if fresh:
                m.write(mark,dict(kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                                  receipt=sha(home/"receipt.json")))
            peak = json.loads(mark.read_bytes())
            require(peak["receipt"]==sha(home/"receipt.json"),"Changed peak record")
            baseline = int((home/"board.csv").read_text().splitlines()[0].split(",")[2])
            metrics = compare(cpu,rec,baseline,peak["kib"])
            implementation = implementation or rec["implementation_snapshot"]
            require(implementation==rec["implementation_snapshot"],"Changed implementation")
            free = json.loads((home/"gpu/metadata.json").read_bytes())["free_mib"]
            runs.append(dict(**metrics,free_mib=free,peak_sha256=sha(mark),**{k:rec[k] for k in
                ("backend","wall_s","performance","device","actual_device","peak_board_mib","board_sha256",
                 "samples","metadata_sha256","arrays_sha256","time_steps","actual_duration_fs","versions")}))
            print(metrics,flush=True)
        results.append(dict(cpu=cpu,runs=runs))
    passed = all(r["passed"] for c in results for r in c["runs"])
    result = dict(**identity,cases=results,implementation=implementation,passed=passed,
                  memory="Whole-board peak minus first sample, MiB. Cumulative maximum child RSS, KiB.")
    path = folder/"results.json.gz"
    if not path.exists():
        with path.open("xb") as f:
            f.write(gzip.compress(json.dumps(result,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    require(json.loads(gzip.decompress(path.read_bytes()))==result and passed,"Review recorded differences")
    bundle = folder/"volume.zip"
    if not bundle.exists():
        with bundle.open("xb") as out:
            m.study_bundle(config,home/"gpu",target=out)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    acquire(p.parse_args().folder.absolute())
