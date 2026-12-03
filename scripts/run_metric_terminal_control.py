"""Run preregistered fresh 40 nm straight-grating reference and device on an admitted CUDA card."""
import argparse
import json
from pathlib import Path

from scripts.metric_terminal_control import STUDIES
from scripts.acquire_metric_study import acquire


def validate_holdout(path):
    rows = json.loads(path.read_text())["cases"]
    if [r["mesh_nm"] for r in rows] != [40,20]:
        raise ValueError("Complete both independent physical grating meshes before launching the follow-up")
    if not (all(r["passes_threefold_late_to_quiet_ratio"] and r["passes_estimated_double_pass_within_240fs"] for r in rows)
            and rows[1]["same_late_interval_across_meshes_within_240fs"]):
        raise ValueError("The blind 20 nm return holdout does not qualify this physical perturbation")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--holdout",required=True,type=Path)
    p.add_argument("--study",required=True,choices=STUDIES)
    a=p.parse_args()
    validate_holdout(a.holdout)
    acquire(a.data.resolve(),a.study)
