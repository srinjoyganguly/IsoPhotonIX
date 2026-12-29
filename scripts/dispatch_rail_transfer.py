"""Use a fresh address space at every transfer checkpoint for sparse factorisation."""
import argparse
import json
import os
from pathlib import Path

from scripts.check_rail_transfer import TRANSFER, PLAN, control, digest, experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", type=int, choices=range(8), required=True)
    args = parser.parse_args()
    plan = json.loads(TRANSFER.read_bytes())
    experiment()
    if digest(PLAN) != plan["refinement_sha256"] or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Control or affinity mismatch")
    w, i = divmod(args.stage, 4)
    wave = plan["wavelength_um"][w]
    folder = args.root/"transfer"
    folder.mkdir(exist_ok=True)
    control(folder/f"{wave}-{i}.json", wave, plan["fem_layers_span_um_flip"][i], True)
