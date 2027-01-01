"""Differential transmission through the registered isolated east bend."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

if __package__:
    from scripts import measure_bend_isolation as bend
else:
    import measure_bend_isolation as bend

ROOT = bend.ROOT
DATA = ROOT/"datasets"
OUT = DATA/"ring-arc01"
FORECAST = ROOT/"docs/verification/arc01.json"
HASH = "2d9b9cf97a3f99bc53b6b3c5c3008e24ff578d6488847c6651ea2fa458dd5501"
ROLES = ("straight","ccw","cw")
sha = bend.obs.sha


def load(p):
    return json.loads(p.read_bytes())


def context(r,j,role):
    from scripts.loaded_ring_x_registration import key,read

    parent = DATA/("ring-grid-z","ring-quarter01")[j]/str(r)
    frozen = parent/"frozen"
    cert = parent/"certificate.json"
    grid = load(frozen/"parent-grid.json")["plus-half"]
    if (r!=grid["resolution"] or grid["vertical_center_shift_cells"]!=j/4 or
            load(cert)["frozen_sources_sha256"]!=sha(frozen/"vertical-manifest.json")
            or role not in ROLES or sha(FORECAST)!=HASH):
        raise ValueError("Unexpected frozen arc")
    # Keep the original lateral registration and restore the actual z
    # before constructing material, ports or sources.
    g = bend.geometry(dict(grid,vertical_center_shift_cells=.5),role)
    g["vertical_center_shift_cells"] = j/4
    source = "top-reference" if role=="cw" else "bottom-reference"
    ref, path = read(parent,key(r,source))
    if ref["certificate_sha256"]!=sha(cert):
        raise ValueError("Incorrect reference")
    name = OUT/f"r{r}-z{j}-{role}.json"
    case = load(cert)["cases"]["plus-half"][str(j/4)]
    registered = dict(geometry=g,role=role,forecast=HASH,identity=bend.experiment_id(parent),
                      worker=sha(__file__),launch=sha(path),memory=sha(parent/"fresh-memory.json"))
    return name,parent,registered,grid,ref,path,case


def inspect_cpu(name,registered,case):
    record = load(name)
    if record["registered"]!=registered:
        raise ValueError("Unregistered placement")
    op = record["operator"]
    if registered["role"]!="straight" and (
            op["min_pair_margin"] < -2e-7 or op["parent_inverse_sha256"]!=case["material_sha256"]
            or op["parent_links_sha256"]!=case["new_links_sha256"]):
        raise ValueError("Incomplete parent or seam checks")
    return record


def worker(r,j,role,reserve):
    from scripts import calibrate_loaded_ring3d as solver, ring_wall_tensor as wall
    from scripts.curved_ring_coupler import tempfile_file
    from scripts.loaded_ring_x_registration import SOURCE_KEYS
    from scripts.reciprocal_ring_wall import fresh_admission, worker_hashes
    from scripts.ring_stage_provenance import fingerprint

    t = time.monotonic()
    name,parent,registered,grid,ref,path,case = context(r,j,role)
    cpu = name.with_suffix(".cpu.json")
    g = registered["geometry"]
    if solver.ROOT!=parent/"frozen":
        raise ValueError("Worker outside original solver tree")
    info = {}
    straight = role=="straight"
    if not straight:
        native = dict(material_sha256=case["material_sha256"],
                      reciprocal_operator=dict(links_sha256=case["new_links_sha256"]))
        bend.bend_patch(solver,grid,g,native,info)
    stage = bend.shortened(solver.stage)
    with np.load(path,allow_pickle=False) as f:
        launch = {k:f[k] for k in SOURCE_KEYS}
        section = f["permittivity_cross_section"]
    if not reserve:
        inv = wall.wall_inverse(g,straight,solver.disk_fractions,solver.lateral_fraction,solver.permittivity)
        material = solver.fingerprint(inv)
        if straight and material!=ref["native"]["material_sha256"]:
            raise ValueError("Incorrect reference material")
        a = 2*g["half_ap"]
        for i,(x,y,z) in enumerate(g["ports"]):
            # The outgoing wave on a turn occupies the opposite rail.
            k = 2*i if not straight else i
            yy = ref["config"]["geometry"]["ports"][k][1]
            for pos in ([x] if i else [x,g["source_x"]]):
                np.testing.assert_array_equal(1/inv[[0,4,8],pos,y:y+a,z:z+a],section[:,yy:yy+a,z:z+a])
        with cpu.open("x") as f:
            json.dump(dict(registered=registered,operator=info,material=material),f,allow_nan=False)
        inspect_cpu(cpu,registered,case)
        print(name.stem,material,info.get("min_pair_margin"))
        return
    baseline = inspect_cpu(cpu,registered,case)
    runtime = solver._ports_runtime("gpu")
    target = runtime[-1]
    if target.platform!="gpu" or "NVIDIA" not in target.device_kind:
        raise RuntimeError("NVIDIA required")
    versions = {k:importlib.metadata.version(k) for k in ("jax","jaxlib","fdtdx","numpy","scipy","tidy3d")}
    payload,ok = fingerprint(solver.ROOT,runtime,versions)
    if not ok:
        raise ValueError("Unverified worker")
    payload["source_files"].update(worker_hashes(solver.ROOT))
    admission = fresh_admission(solver.ROOT,g,target,payload)
    if admission["available_at_launch_mib"]<reserve:
        raise MemoryError("Insufficient memory for arc")
    fields,meta = stage(runtime,g,158. if straight else 125.,straight,launch)
    perf = meta["performance"]
    if (perf["platform"]!="gpu" or perf["cuda_event_elapsed_seconds"]<=0 or
            meta["material_sha256"]!=baseline["material"] or info!=baseline["operator"]):
        raise ValueError("Unexpected native execution")
    for k,v in launch.items():
        np.testing.assert_array_equal(fields[k],v)
    raw = name.with_suffix(".npz")
    with tempfile_file(raw,"wb") as f:
        np.savez_compressed(f,**fields)
    with tempfile_file(name,"w") as f:
        json.dump(dict(registered=registered,cpu=sha(cpu),native=meta,versions=versions,fields=sha(raw),
                       admission=admission,reserved_mib=reserve,
                       peak_bytes=(target.memory_stats() or {}).get("peak_bytes_in_use"),
                       through_export_seconds=time.monotonic()-t),f,allow_nan=False)
    print(name.stem,perf["steps"],perf["cuda_event_elapsed_seconds"])


def reserve_mib(r):
    peaks=[]
    for role in ROLES:
        name=DATA/"ring-leakage"/f"r{r}-{role}.json"
        rec=load(name)
        event,=(t for t in map(load,name.parent.glob(name.stem+"-*.telemetry.json"))
                if t["stage_sha256"]==sha(name) and t["returncode"]==0)
        used=[s[1] for s in event["samples"]]
        peaks.extend([(rec["peak_bytes"] or 0)/2**20,max(used)-used[0]])
    return 2048+1.4*max(peaks)


def campaign(r,j,gpu):
    from scripts import prepare_quarter01 as q,forecast_arc01
    from scripts.calibrate_layout_ports3d import gpu_lock_path
    from scripts.run_ring_direction_campaign import observed_run
    if forecast_arc01.forecast(DATA)!=load(FORECAST):
        raise ValueError("Changed registered predictions")
    OUT.mkdir(exist_ok=True)
    parent=context(r,j,ROLES[0])[1]
    frozen=parent/"frozen"
    preparation=q if j else q.base
    for key,body in preparation.sources(DATA,r).items():
        if (frozen/key).read_bytes()!=body:
            raise ValueError("Changed source "+key)
    preparation.verify_ports(DATA,r)
    env=dict(os.environ,PYTHONPATH=str(frozen),PYTHONDONTWRITEBYTECODE="1",
             ISOPHOTONIX_RING_LINK_DIRECTORY=str(parent/"wall"),
             PHOTONICS_RING_MEMORY_PLAN=str(parent/"fresh-memory.json"))
    if gpu and (env.get("XLA_CLIENT_MEM_FRACTION")!="0.375" or env.get("XLA_PYTHON_CLIENT_PREALLOCATE")!="false"):
        raise ValueError("Incorrect GPU allocator")
    with (gpu_lock_path() if gpu else OUT/"cpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reserve=reserve_mib(r) if gpu else 0
        for role in ROLES:
            name,_,registered,_,_,_,case=context(r,j,role)
            args=[sys.executable,"-B",str(Path(__file__).resolve()),str(r),str(j),"--worker",role,str(reserve)]
            cpu=name.with_suffix(".cpu.json")
            if not gpu and not cpu.exists():
                subprocess.run(args,cwd=frozen,env=env,check=True)
            inspect_cpu(cpu,registered,case)
            if gpu:
                raw=name.with_suffix(".npz")
                if not name.exists():
                    if raw.exists():
                        raise ValueError("Unpaired fields")
                    log=OUT/f"{name.stem}-{time.time_ns()}.log"
                    with log.open("x") as f:
                        observed_run(args,frozen,env,f,log.with_suffix(".telemetry.json"),name)
                row=load(name)
                if row["registered"]!=registered or row["fields"]!=sha(raw) or row["cpu"]!=sha(cpu):
                    raise ValueError("Changed field record")
                print(name.stem,row["native"]["performance"]["cuda_event_elapsed_seconds"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("r",type=int,choices=(24,28))
    p.add_argument("j",type=int,choices=(0,1))
    p.add_argument("--gpu",action="store_true")
    p.add_argument("--worker",nargs=2)
    a=p.parse_args()
    if a.worker:
        worker(a.r,a.j,a.worker[0],float(a.worker[1]))
    else:
        campaign(a.r,a.j,a.gpu)
