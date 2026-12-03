"""Check a private Studio receipt against a registered study and preserve the measured arrays for replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil


def preserve(ui,run_root,destination,platform):
    report=json.loads(ui.read_bytes())
    job=report.get("private_job_id","")
    if not re.fullmatch(r"[0-9a-f]{32}",job) or report.get("requested_target")!="fdtdx/"+platform:
        raise ValueError("Unexpected local Studio measurement identity.")
    if (report.get("modal_rows"),report.get("field_rows"),report.get("flow_rows"))!=(8,12,6):
        raise ValueError("The complete native observations did not appear in Studio.")
    root=(run_root/job).resolve()
    if root.parent!=run_root.resolve() or not root.is_dir():
        raise ValueError("Invalid native measurement directory.")
    cfg=json.loads((destination/"config.json").read_bytes())
    if json.loads((root/"config.json").read_bytes())!=cfg or cfg["device"]!=platform:
        raise ValueError("The registered physical design differs from the GUI acquisition.")
    meta=json.loads((root/"metadata.json").read_bytes());t=meta["performance"]
    if t["platform"]!=platform or t["steps"]<=0 or (platform=="gpu" and (not t["cuda_event_elapsed_seconds"] or t["cuda_event_elapsed_seconds"]<=0)):
        raise ValueError("Native platform and synchronized CUDA timings are required for the GPU receipt.")
    for filename in ("metadata.json","arrays.npz","implementation.zip"):
        src=root/filename;dst=destination/filename
        if dst.exists():
            if hashlib.sha256(src.read_bytes()).digest()!=hashlib.sha256(dst.read_bytes()).digest():
                raise ValueError("Existing acquired data differs; preserve both runs.")
        else:
            try:os.link(src,dst)
            except OSError:shutil.copyfile(src,dst)
    return {k:v for k,v in report.items() if k!="private_job_id"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("receipt","runs","output","summary"):p.add_argument(name,type=Path)
    p.add_argument("--platform",choices=["cpu","gpu"],required=True);a=p.parse_args()
    a.summary.write_text(json.dumps(preserve(a.receipt,a.runs,a.output,a.platform),indent=2)+"\n")
