"""Freeze both host placements before the serial NVIDIA lead tests."""
import argparse
import json
from pathlib import Path

from scripts import metric_lead as lead
from scripts.acquire_metric_study import acquire
from scripts.finite_metric_admission import PROTOCOL
from scripts.measure_finite_metric import make, sha
from scripts.metric_native_checkpoint import durable_json
from scripts.metric_physical_study import provenance
from scripts.run_metric_transverse import overlay


def inputs(root, study, role):
    src = Path(__file__)
    return {key: sha(src.with_name(key+".py")) for key in (
        "run_metric_lead", "measure_finite_metric", "metric_terminal_control", "metric_collection",
        "metric_axial30", "metric_taper_refinement", "metric_etch_refinement", "metric_native_checkpoint",
        "finite_grating_metric_grid", "finite_metric_evolution", "metric_duration")} | {
        "control": sha(lead.control(root, study, role)[0]), **provenance(study, PROTOCOL, sha)}


def main(root, study, run):
    overlay(root)
    home = root/"lead"
    home.mkdir(exist_ok=True)
    path = home/(study+"-preflight.json")
    records = {}
    for role in ("reference", "device"):
        pins = inputs(root, study, role)
        if run:
            if json.loads(path.read_bytes())[role]["sources"] != pins:
                raise ValueError("Changed host plan inputs")
            continue
        target, cfg, key, native, arrays, meta, coords = make("tidy3d", 20, role, "cpu", "plan", study=study)
        if target.platform != "cpu":
            raise ValueError("Wrong preflight target")
        lead.check_native(root, meta, coords, host=True)
        records[role] = dict(sources=pins, metadata=meta)
        print(study, role, meta["half_y_shape"], meta["verified_native_slices"], flush=True)
        del arrays, native, key, cfg
    if run:
        acquire(home, study)
    else:
        if not path.exists():
            durable_json(path, records)
        if json.loads(path.read_bytes()) != json.loads(json.dumps(records)):
            raise ValueError("Different prior host plan")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", choices=lead.GRID)
    parser.add_argument("--acquire", action="store_true")
    args = parser.parse_args()
    main(args.root.resolve(), args.study, args.acquire)
