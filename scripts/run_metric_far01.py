"""Host preflight or one registered memory/field batch for the complementary taper."""
import argparse
import json
from pathlib import Path

from scripts import metric_physical_study as registry, metric_far01 as trial
from scripts.acquire_metric_study import acquire
from scripts.batch_metric_lead import advance_role
from scripts.finite_metric_admission import PROTOCOL
from scripts.measure_finite_metric import make
from scripts.metric_native_checkpoint import durable_json, sha
from scripts.run_metric_transverse import overlay

FORECAST = "bcd3cdb351e0888880847888d5b5e8fde06d531c30a219e32d1c30313be4eb1f"
HERE = Path(__file__).resolve().parent


def inputs(root):
    overlay(root)
    package = HERE/"far01/scripts"
    if (Path(registry.__file__).resolve() != package/"metric_physical_study.py"
            or registry.module(trial.STUDY) is not trial):
        raise ValueError("Use the dedicated scripts/far01 and pinned SDK paths")
    for module in (advance_role, acquire, make):
        if Path(module.__globals__["__file__"]).resolve().parent != HERE:
            raise ValueError("Worker outside the original checkout")
    if sha(trial.FORECAST) != FORECAST or trial.predict(root) != json.loads(trial.FORECAST.read_bytes()):
        raise ValueError("Forecast differs from registered inputs")
    modules = ("run_metric_far01", "check_metric_echo", "cross_taper_returns", "metric_axial35", "metric_axial30", "measure_finite_metric",
               "profile_finite_metric", "batch_metric_lead", "finite_metric_admission",
               "finite_metric_evolution", "metric_etch_refinement", "metric_collection",
               "metric_taper_refinement", "metric_native_checkpoint", "metric_duration",
               "finite_grating_metric_grid", "metric_observation_plane", "acquire_metric_study",
               "reduce_finite_metric_device", "calibrate_finite_grating")
    return dict(forecast=FORECAST, package=sha(package/"__init__.py"),
                modules={m: sha(HERE/(m+".py")) for m in modules},
                **registry.provenance(trial.STUDY, PROTOCOL, sha))


def plan(root):
    result = {}
    for role in ("reference", "device"):
        target, cfg, key, native, arrays, m, coords = make("tidy3d", 20, role, "cpu", "plan", study=trial.STUDY)
        if target.platform != "cpu":
            raise ValueError("Preflight must run on CPU")
        old = trial.check_native(root, m, coords, host=True)
        result[role] = dict(control=sha(old), metadata=m)
        print(role, m["half_y_shape"], m["verified_native_slices"], flush=True)
        del cfg, key, native, arrays
    return result


def verify(root, path, pins):
    record = json.loads(path.read_bytes())
    if record["sources"] != pins or set(record["stages"]) != {"reference", "device"}:
        raise ValueError("Incompatible preflight")
    for k, v in record["stages"].items():
        if v["control"] != sha(trial.base.control(root, k)) or v["metadata"]["role"] != k:
            raise ValueError("Changed baseline or role")
    return record


def driver(root, windows, host_sha):
    pins = inputs(root)
    home = root/"far01"
    home.mkdir(exist_ok=True)
    path = home/"preflight.json"
    if windows is None:
        candidate = json.loads(json.dumps(dict(sources=pins, stages=plan(root)), allow_nan=False))
        if not path.exists():
            durable_json(path, candidate)
        if verify(root, path, pins) != candidate:
            raise ValueError("Host placement changed")
        print(sha(path))
    else:
        if sha(path) != host_sha:
            raise ValueError("Supply the registered CPU certificate digest")
        verify(root, path, pins)
        if advance_role(home/trial.STUDY, trial.STUDY, windows):
            acquire(home, trial.STUDY)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--windows", type=int, help="Omit on CPU, 0 profiles on CUDA, positive for field windows.")
    p.add_argument("--host-sha")
    args = p.parse_args()
    driver(args.root.resolve(), args.windows, args.host_sha)
