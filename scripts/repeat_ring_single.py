"""Repeat the single-bus experiment after WSL board-query timeouts.

Run python -m scripts.repeat_ring_single datasets/ring-single-repeat.
Only the parent monitor changes. The original 15 s calls timed out while
the GPU was busy. Log each actual query interval, including errors. Keep
the same telemetry checks, native event clock and frozen child worker.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
from unittest.mock import patch

from scripts import measure_ring_single as stage
from scripts import run_ring_direction_campaign as monitor


def sample():
    query = "memory.used,memory.free,utilization.gpu,power.draw,temperature.gpu,clocks.sm"
    raw = subprocess.check_output([shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi",
                                   "--query-gpu="+query, "--format=csv,noheader,nounits"],
                                  text=True, timeout=180, stderr=subprocess.DEVNULL)
    line, = raw.strip().splitlines()
    values = [float(v) for v in line.split(",")]
    if len(values)!=6:
        raise ValueError("Incomplete board sample")
    return values


def repeat(folder):
    folder.mkdir(exist_ok=True)
    log = folder/("query-"+str(time.time_ns())+".jsonl")
    with log.open("x") as out:
        def timed():
            query = dict(start_ns=time.time_ns())
            try:
                query["sample"] = sample()
                return query["sample"]
            finally:
                query["end_ns"] = time.time_ns()
                print(json.dumps(query),file=out,flush=True)
        with patch.object(monitor,"device_sample",timed):
            stage.bind(stage.arm.campaign)(folder.resolve())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    repeat(parser.parse_args().folder)
