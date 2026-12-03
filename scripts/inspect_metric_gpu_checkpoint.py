"""Verify one paused native GPU grating acquisition and summarize the measured work without scoring a spectrum."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.metric_native_checkpoint import known_file, sha


def measure(directory):
    manifest=json.loads((directory/"resume.json").read_bytes())
    binding=manifest["binding"];steps=manifest["end"]
    if binding["device"] not in ("cuda:0","gpu:0") or binding["device_kind"].lower().find("nvidia")==-1:
        raise ValueError("This receipt requires a physical NVIDIA checkpoint.")
    state=known_file(directory,manifest["state_file"])
    if sha(state)!=manifest["state_sha256"]:
        raise ValueError("Native checkpoint integrity failed.")
    intervals=[]
    for row in manifest["windows"]:
        obs=known_file(directory,row["file"])
        if sha(obs)!=row["sha256"] or row["performance"]["cuda_event_elapsed_seconds"] is None:
            raise ValueError("Native field or CUDA event evidence is missing.")
        intervals.append({k:row["performance"][k] for k in ("cells","grid_shape","steps","simulated_time_fs","compile_seconds","cuda_event_elapsed_seconds","synchronized_step_seconds","million_cell_steps_per_second")})
        with np.load(obs,allow_pickle=False) as data:
            if not np.isfinite(data["upper"]).all():
                raise ValueError("Nonfinite signed checkpoint fields.")
            intervals[-1]["upper_shape"]=list(data["upper"].shape)
            intervals[-1]["field_sha256"]=row["sha256"]
    stem=directory.name.removesuffix("-resume")
    samples=[]
    for path in sorted(directory.parent.glob(stem+"-resource-*.json")):
        r=json.loads(path.read_bytes())
        if r["worker_sha256"]!=binding["worker_sha256"]:
            raise ValueError("Resource receipt and original acquisition differ.")
        samples.append(r)
    if not samples:raise ValueError("The paused process has not finalized its device telemetry.")
    return dict(scope="Incomplete native incident or device acquisition. Fields and Yee/PML state are durable. The completed steps and elapsed CUDA time are measured. No unsampled time, guided power or commercial agreement is inferred.",
                geometry=binding["geometry"],role=binding["role"],mesh_nm=binding["local_tooth_nm"],grid=binding["half_y_shape"],
                gpu=binding["device_kind"],dt_fs=binding["dt_seconds"]*1e15,reached_step=steps,observed_fs=steps*binding["dt_seconds"]*1e15,
                elapsed_cuda_seconds=sum(i["cuda_event_elapsed_seconds"] for i in intervals),synced_seconds=sum(i["synchronized_step_seconds"] for i in intervals),
                global_peak_mib=max(s["telemetry"]["global_peak_mib"] for s in samples),resource_samples=sum(s["telemetry"]["samples"] for s in samples),
                current_restart_state_bytes=state.stat().st_size,verified_restart_sha256=manifest["state_sha256"],
                protocol_sha256=binding["protocol_sha256"],original_worker_sha256=binding["worker_sha256"],intervals=intervals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--checkpoint",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();r=measure(a.checkpoint)
    with a.output.open("x") as f:json.dump(r,f,indent=2,allow_nan=False);f.write("\n")
    print(r["reached_step"],r["elapsed_cuda_seconds"],r["global_peak_mib"])
