"""Native preflight and bounded propagation for the independently forecast 35 nm grating."""
import argparse
import json
from pathlib import Path

from scripts import metric_axial35 as trial, metric_physical_study as studies
from scripts.acquire_metric_study import acquire
from scripts.batch_metric_lead import advance_role
from scripts.finite_metric_admission import PROTOCOL
from scripts.measure_finite_metric import make
from scripts.metric_native_checkpoint import durable_json, sha
from scripts.run_metric_transverse import overlay

FORECAST_SHA = "26ad2fc70d14c9e2c2297bbcf6acbce5ebbb99c0aeb2c585f6d1c5e7d1c9a73c"


def inputs(root):
    if sha(trial.FORECAST) != FORECAST_SHA or trial.predict(root) != json.loads(trial.FORECAST.read_bytes()):
        raise ValueError("The pre-acquisition forecast or inputs have changed")
    sources = {name:sha(Path(__file__).with_name(name+".py")) for name in (
        "run_metric_axial35", "metric_axial30", "measure_finite_metric", "batch_metric_lead",
        "profile_finite_metric", "finite_metric_admission", "finite_metric_evolution",
        "metric_etch_refinement", "metric_collection", "metric_taper_refinement",
        "metric_native_checkpoint", "metric_duration", "finite_grating_metric_grid",
        "metric_observation_plane", "acquire_metric_study")}
    return dict(forecast=FORECAST_SHA, **sources, **studies.provenance(trial.STUDY,PROTOCOL,sha))


def plan(root):
    stages = {}
    for role in ("reference", "device"):
        target,cfg,key,native,arrays,meta,coords = make("tidy3d",20,role,"cpu","plan",study=trial.STUDY)
        if target.platform != "cpu":
            raise ValueError("The placement test requires CPU")
        ctrl = trial.check_native(root, meta, coords, host=True)
        stages[role] = dict(control=sha(ctrl), metadata=meta)
        print(role,meta["half_y_shape"],meta["verified_native_slices"],flush=True)
        del cfg,key,native,arrays
    return stages


def driver(root, windows):
    overlay(root)
    home = root/"axial35"
    home.mkdir(exist_ok=True)
    host = home/"preflight.json"
    pins = inputs(root)
    if windows is None:
        candidate = json.loads(json.dumps(dict(sources=pins, stages=plan(root)),allow_nan=False))
        if not host.exists():
            durable_json(host,candidate)
        if json.loads(host.read_bytes()) != candidate:
            raise ValueError("Different host placement")
        return
    record = json.loads(host.read_bytes())
    if record["sources"] != pins or set(record["stages"]) != {"reference", "device"}:
        raise ValueError("Changed preflight")
    for role,entry in record["stages"].items():
        if entry["control"] != sha(trial.parent.control(root,role)):
            raise ValueError("Changed control")
    if advance_role(home/trial.STUDY,trial.STUDY,windows):
        acquire(home,trial.STUDY)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--windows",type=int,help="Omit for host preflight. 0 for memory profiling, positive for propagation.")
    args = p.parse_args()
    driver(args.root.resolve(),args.windows)
