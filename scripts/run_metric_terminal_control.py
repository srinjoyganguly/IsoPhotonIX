"""Run preregistered fresh 40 nm straight-grating reference and device on an admitted CUDA card."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.measure_finite_metric import sha
from scripts.metric_terminal_control import PROTOCOL, STUDIES
from scripts.profile_finite_metric import main as memory_profile


def validate_holdout(path):
    rows = json.loads(path.read_text())["cases"]
    if [r["mesh_nm"] for r in rows] != [40,20]:
        raise ValueError("Complete both independent physical grating meshes before launching the follow-up")
    if not (all(r["passes_threefold_late_to_quiet_ratio"] and r["passes_estimated_double_pass_within_240fs"] for r in rows)
            and rows[1]["same_late_interval_across_meshes_within_240fs"]):
        raise ValueError("The blind 20 nm return holdout does not qualify this physical perturbation")


def acquire(parent, study):
    folder = parent / study
    native, memory = folder / "native", folder / "memory"
    for location in (native,memory):
        location.mkdir(parents=True,exist_ok=True)
    for first,follow in ((("compact",40),("compact",20)), (("compact",20),("tidy3d",40))):
        if not memory_profile(memory,first,follow,study):
            raise RuntimeError("The measured CUDA card did not admit this physical shape")
    worker = Path(__file__).with_name("measure_finite_metric.py")
    for role in ("reference","device"):
        receipt = native/f"tidy3d-mirror-y-40nm-{role}-run-gpu.json"
        if receipt.exists():
            row = json.loads(receipt.read_bytes())
            if (row.get("terminal_control")!=study or row["protocol_sha256"]!=sha(PROTOCOL)
                    or row["worker_sha256"]!=sha(worker) or row["raw_sha256"]!=sha(receipt.with_suffix(".npz"))):
                raise ValueError("Existing native terminal control differs from this registered source")
            continue
        subprocess.run([sys.executable,"-m","scripts.measure_finite_metric","--geometry","tidy3d","--mesh-nm","40",
            "--role",role,"--stage","run","--device","gpu","--output",str(native),"--terminal-control",study,
            "--admission",str(memory/f"tidy3d-40nm-{role}-admission.json")],check=True)
    # Each spectrum is recomputed from the actual registered matched native E/H archive.
    destination=folder/"spectrum.json"
    with TemporaryDirectory(dir=folder) as tmp:
        fresh=Path(tmp)/"spectrum.json"
        subprocess.run([sys.executable,"-m","scripts.reduce_finite_metric_device","--geometry","tidy3d","--data",
                        str(native),"--mesh-nm","40","--output",str(fresh)],check=True)
        if destination.exists():
            if json.loads(destination.read_bytes())!=json.loads(fresh.read_bytes()):
                raise ValueError("Stored terminal spectrum differs from its measured native fields")
        else:
            fresh.replace(destination)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--holdout",required=True,type=Path)
    p.add_argument("--study",required=True,choices=STUDIES)
    a=p.parse_args()
    validate_holdout(a.holdout)
    acquire(a.data.resolve(),a.study)
