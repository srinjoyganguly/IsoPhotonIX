"""Run the certified half-cell-z ring sequentially, measuring fresh GPU capacity and native times."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.calibrate_layout_ports3d import gpu_lock_path
from scripts.loaded_ring_x_registration import ROOT,digest,key,read
from scripts.ring_vertical_device import ROLES
from scripts.run_ring_direction_campaign import observed_run


def run(data):
    data=data.resolve();frozen=data/"frozen";cert=data/"certificate.json"
    if not cert.exists() or json.loads(cert.read_bytes())["frozen_sources_sha256"]!=digest(frozen/"vertical-manifest.json"):
        raise ValueError("The geometry and frozen numerical program have not been certified.")
    certificate=json.loads(cert.read_bytes())
    mesh=certificate.get("mesh",24)
    if mesh not in (20,24,28):raise ValueError("Only the registered 20, 24 and 28 cell meshes are supported.")
    base_mesh={20:16,24:20,28:24}[mesh]
    scale=certificate.get("duration_scale",1)
    if scale!=1 and (mesh!=24 or scale!=2 or not certificate.get("parent_acquisition_id")):
        raise ValueError("Unknown duration holdout.")
    env=dict(os.environ,PYTHONPATH=str(frozen),XLA_PYTHON_CLIENT_PREALLOCATE="false",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    if "static_qualification_sha256" in certificate:
        static=ROOT/"docs/verification/ring-matched-wall.json"
        if digest(static)!=certificate["static_qualification_sha256"] or not json.loads(static.read_bytes())["admit_full_gpu"]:
            raise ValueError("Independent physical wall qualification is missing.")
        if mesh==24:
            prior=ROOT/"docs/verification/ring-matched-wall-device.json"
            if not prior.is_file() or not json.loads(prior.read_bytes())["matched_wall_comparison"]["r20_registered_structural_remedy_pass"]:
                raise ValueError("The 20-cell dynamical wall result did not admit a finer GPU confirmation.")
        if mesh==28:
            validation=ROOT/"docs/verification/ring-matched-wall-r24-device.json"
            if not validation.is_file():
                raise ValueError("Independent r28 capacity measurement requires the inspected r24 result.")
            report=json.loads(validation.read_bytes())
            certified=report["matched_wall_comparison"]["source_and_basis_verification"]
            clean=all(x["identical_source"] and x["identical_basis"] for x in certified.values())
            peaks_qualified=all(p["qualified"] for p in report["all_three_peaks"])
            if not peaks_qualified:
                holdout=ROOT/"docs/verification/ring-r24-duration.json"
                if holdout.is_file():
                    extended=json.loads(holdout.read_bytes())["duration_only_test"]
                    peaks_qualified=(extended["parent_optical_receipt_sha256"]==digest(validation) and extended["all_physical_time_checks_pass"])
            if not (clean and report["native_stability"]["usable_spectrum"] and not report["temporal_extension_trigger"] and peaks_qualified):
                raise ValueError("The registered r24 fields did not meet the physical/time-domain prerequisites.")
        env["ISOPHOTONIX_RING_LINK_DIRECTORY"]=str(data/"wall")
    # The FDTDX CUDA import is responsible for the actual backend and verifies device.platform.
    # Match the archived profile's automatic backend selection, then explicitly select/verify GPU.
    env.pop("JAX_PLATFORMS",None)
    with gpu_lock_path().open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        memory=data/"fresh-memory.json"
        if not memory.exists():
            command=[sys.executable,"scripts/profile_ring_wall_memory.py","--source",str(frozen),"--vendor","lumerical",
                     "--base-mesh",str(base_mesh),"--candidate-mesh",str(mesh),"--model","reciprocal-wall","--output",str(memory)]
            with (data/f"memory-{time.time_ns()}.log").open("x") as stream:
                subprocess.run(command,cwd=frozen,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        for role in ROLES:
            name=key(mesh,role,scale if role=="plus-half" else 1);m=data/(name+".json")
            if m.exists():
                old,_=read(data,name)
                if old["certificate_sha256"]!=digest(cert):raise ValueError("Unrelated checkpoint cannot be reused.")
                continue
            log=data/f"{name}-{time.time_ns()}.log"
            with log.open("x") as stream:
                observed_run([sys.executable,"-m","scripts.ring_vertical_device",role,str(data)],frozen,env,stream,
                             log.with_suffix(".telemetry.json"),m)
            receipt,_=read(data,name)
            print(name,receipt["native"]["performance"]["cuda_event_elapsed_seconds"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    run(p.parse_args().data)
