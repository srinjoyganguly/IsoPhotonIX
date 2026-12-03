"""Sample global NVIDIA memory while a specific native grating supervisor runs."""
import argparse
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import time


def process_identity(proc):
    # Fields after the executable's closing parenthesis start at stat field 3.
    suffix = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
    return int(suffix[1]), suffix[19], suffix[0]


def native_stage(supervisor, geometry, resolution, procfs=Path("/proc")):
    # The grating dispatcher directly spawns and waits for each native Python stage.
    for process in procfs.iterdir():
        if not process.name.isdigit():
            continue
        try:
            parent, _, state = process_identity(process)
            if parent != supervisor or state == "Z":
                continue
            args = (process / "cmdline").read_bytes().decode().split("\0")
            if len(args) < 2 or Path(args[1]).name != "calibrate_finite_grating.py":
                continue
            matches = (args[args.index("--device") + 1] == "gpu"
                       and args[args.index("--geometry") + 1] == geometry
                       and args[args.index("--resolution") + 1] == str(resolution))
            if matches:
                role = args[args.index("--stage") + 1]
                if role in ("reference", "device"):
                    return role
        except (OSError, UnicodeDecodeError, ValueError, IndexError):
            continue
    return None


def summarize(samples):
    roles = {}
    for role in ("reference", "device"):
        rows = [s for s in samples if s["stage"] == role]
        if rows:
            roles[role] = dict(samples=len(rows), observed_span_seconds=rows[-1]["monotonic_s"] - rows[0]["monotonic_s"],
                               min_used_mib=min(r["used_mib"] for r in rows), max_used_mib=max(r["used_mib"] for r in rows),
                               min_free_mib=min(r["free_mib"] for r in rows), max_utilization_percent=max(r["util_pct"] for r in rows),
                               median_utilization_percent=median(r["util_pct"] for r in rows))
    return roles


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=("lumerical", "tidy3d"), required=True)
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--supervisor", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    command = [shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi",
               "--query-gpu=memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"]
    supervisor = Path("/proc") / str(args.supervisor)
    _, start_ticks, _ = process_identity(supervisor)
    start = time.monotonic()
    rows = []
    failed = 0
    with args.output.open("x", buffering=1) as log:
        while supervisor.exists():
            try:
                _, observed_ticks, state = process_identity(supervisor)
                if observed_ticks != start_ticks or state == "Z":
                    break
            except FileNotFoundError:
                break
            before = native_stage(args.supervisor, args.geometry, args.resolution)
            try:
                readings = subprocess.check_output(command, timeout=10, text=True).strip().splitlines()
                if len(readings) != 1:
                    raise ValueError("Require one local GPU.")
                used, free, util = map(int, readings[0].split(","))
                after = native_stage(args.supervisor, args.geometry, args.resolution)
                sample = dict(monotonic_s=round(time.monotonic() - start, 3), stage=before if before == after else None,
                              used_mib=used, free_mib=free, util_pct=util)
                rows.append(sample)
                log.write(json.dumps(sample) + "\n")
            except (OSError, subprocess.SubprocessError, ValueError):
                failed += 1
            time.sleep(0.75)
    info = dict(scope="Global single-device framebuffer, including desktop and driver use. Sampled maxima are "
                      "lower bounds on peak occupancy. Native receipts contain CUDA event durations.",
                geometry=args.geometry, resolution=args.resolution, wall_seconds=time.monotonic() - start,
                total_samples=len(rows), failed_samples=failed, stages=summarize(rows))
    with args.summary.open("x") as out:
        json.dump(info, out, indent=2, allow_nan=False)
        out.write("\n")
