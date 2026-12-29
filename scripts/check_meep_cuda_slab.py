"""Compare measured 2D Meep CUDA and CPU results from the same isolated worker."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from backend.capabilities import capabilities
from backend.model import WaveguideConfig
from backend.reproduce import study_bundle
from backend.runtime import ROOT, interpreter
from backend.solver_environment import native_target_matches

PLAN = ROOT/"docs/verification/meep-cuda-slab-protocol.json"
KEYS = ("field","epsilon","frames","times_fs","x_um","y_um")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def solve(folder, config, worker):
    device = config["device"]
    path = folder/(device+".json")
    run = folder/device
    with path.open("x") as f:
        json.dump(config,f)
    # Match both executions to the same interpreter without changing the registry.
    env = dict(os.environ,MEEP_PYTHON=worker,MEEP_GPU_PYTHON=worker)
    with (folder/(device+".log")).open("x") as log:
        start = perf_counter()
        subprocess.run([sys.executable,str(ROOT/"scripts/run_simulation.py"),str(path),"--output",str(run)],
                       cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        wall = perf_counter()-start
    metadata = json.loads((run/"metadata.json").read_bytes())
    if (metadata["config"]!=config or not native_target_matches(config,metadata)
            or metadata["versions"]["meep"]!="1.37.0"):
        raise ValueError("Unexpected configuration, version or native backend")
    return dict(wall_s=wall,metadata_sha256=digest(run/"metadata.json"),arrays_sha256=digest(run/"arrays.npz"),
                **{k:metadata[k] for k in ("actual_device","versions","time_steps","time_step_fs",
                    "actual_duration_fs","timings","field_shape","frame_count","implementation_snapshot")}),metadata


def compare(cpu,gpu):
    if set(cpu)!=set(gpu) or set(cpu)!=set(KEYS):
        raise ValueError("Different or missing slab samples")
    results = {}
    for key in KEYS:
        a,b=cpu[key],gpu[key]
        if (a.shape!=b.shape or a.dtype!=b.dtype or not a.size
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError("Incompatible or nonfinite "+key)
        if key=="field" and (not np.any(a) or not np.any(b)):
            raise ValueError("No electric field")
        results[key] = dict(shape=list(a.shape),dtype=a.dtype.str,
                            cpu_sha256=sha256(a.tobytes()).hexdigest(),gpu_sha256=sha256(b.tobytes()).hexdigest(),
                            exact=a.tobytes()==b.tobytes(),maximum_absolute=float(np.max(abs(a-b))))
    return results


def acquire(folder):
    folder.mkdir()
    protocol = json.loads(PLAN.read_bytes())
    worker = str(Path(interpreter("meep","gpu")).absolute())
    probe, = capabilities(refresh=True,target=("meep","gpu"))["targets"]
    with (folder/"probe.json").open("x") as f:
        json.dump(probe,f,allow_nan=False)
    if not probe["available"] or probe["version"]!="1.37.0" or probe["actual_platform"]!="gpu":
        raise RuntimeError(probe.get("reason","Unverified Meep CUDA probe"))
    records=[]
    for i,changes in enumerate(protocol["cases"]):
        current=folder/str(i)
        current.mkdir()
        config=WaveguideConfig(**changes).model_dump()
        cpu,_=solve(current,config,worker)
        requested=dict(config,device="gpu")
        gpu,meta=solve(current,requested,worker)
        matched=("versions","time_steps","time_step_fs","actual_duration_fs","frame_count","implementation_snapshot")
        if any(cpu[k]!=gpu[k] for k in matched):
            raise ValueError("Clock, source or version mismatch")
        with np.load(current/"cpu/arrays.npz") as a,np.load(current/"gpu/arrays.npz") as b:
            arrays=compare(a,b)
        records.append(dict(config=requested,cpu=cpu,gpu=gpu,arrays=arrays,backend=meta["meep_backend"],
                            device=meta["device_name"],passed=all(r["exact"] for r in arrays.values())))
        if i==0:
            with (folder/"slab.zip").open("xb") as out:
                study_bundle(requested,current/"gpu",target=out)
    return dict(protocol_sha256=digest(PLAN),script_sha256=digest(Path(__file__)),probe=probe,cases=records,
                passed=all(r["passed"] for r in records))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory",type=Path)
    args=parser.parse_args()
    folder=args.new_directory.absolute()
    result=acquire(folder)
    with (folder/"results.json").open("x") as stream:
        json.dump(result,stream,allow_nan=False,indent=2)
        stream.write("\n")
    if not result["passed"]:
        raise SystemExit("Meep CUDA differs from matched CPU control. See results.json.")
