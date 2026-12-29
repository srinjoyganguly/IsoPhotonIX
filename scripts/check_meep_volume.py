"""Restartable matched CPU and NVIDIA controls for finite-height Meep guides."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from backend.runtime import ROOT, interpreter
from backend.reproduce import study_bundle
from backend.solver_environment import native_target_matches
from backend.source_snapshot import verify_implementation
from backend.study3d import example3d, parse_study
from scripts import check_meep_cuda_slab as slab

PLAN = ROOT / "docs/verification/meep-volume-protocol.json"
KEYS = ("field", "fields", "epsilon", "x_um", "y_um", "z_um")


def inspect(arrays, grid):
    if set(arrays) != set(KEYS):
        raise ValueError("Unexpected set of measured arrays")
    shape = tuple(reversed(grid))
    fingerprints = {}
    for key in KEYS:
        value = arrays[key]
        expected = ((3, *shape) if key == "fields" else shape if key in ("field", "epsilon")
                    else (grid["xyz".index(key[0])],))
        if value.shape != expected or not np.isfinite(value).all():
            raise ValueError("Invalid " + key)
        if key.endswith("_um") and not np.all(np.diff(value) > 0):
            raise ValueError("Invalid coordinates")
        fingerprints[key] = dict(shape=list(value.shape), dtype=value.dtype.str,
                                 sha256=sha256(value.tobytes()).hexdigest())
    if arrays["fields"][1].tobytes() != arrays["field"].tobytes():
        raise ValueError("Inconsistent Ey view")
    downstream = float(np.max(np.abs(arrays["field"][:, :, arrays["x_um"] > 0])))
    if downstream <= 1e-6:
        raise ValueError("No downstream signal")
    return fingerprints, downstream


def write(path, data):
    with path.open("x") as out:
        json.dump(data, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def trial(home, config, worker, identity):
    device = config["device"]
    run = home / device
    path = home / "receipt.json"
    if not path.exists():
        home.mkdir()
        record, _ = slab.solve(home, config, worker)
        write(path, dict(identity=identity, measurement=record))
    saved = json.loads(path.read_bytes())
    meta = json.loads((run / "metadata.json").read_bytes())
    plan = parse_study(config).estimate()
    rec = saved["measurement"]
    if (saved["identity"] != identity or meta["config"] != config or not native_target_matches(config, meta)
            or rec["metadata_sha256"] != slab.digest(run / "metadata.json")
            or rec["arrays_sha256"] != slab.digest(run / "arrays.npz")
            or device == "gpu" and rec["board_sha256"] != slab.digest(home / "board.csv")
            or any(rec[key] != meta[key] for key in rec.keys() & meta.keys())
            or meta["grid_shape"] != plan["grid"] or meta["time_steps"] != plan["estimated_steps"]
            or not math.isclose(meta["actual_duration_fs"], meta["time_step_fs"] * meta["time_steps"], rel_tol=1e-6)
            or abs(meta["actual_duration_fs"]-config["duration_fs"]) > meta["time_step_fs"]):
        raise ValueError("Changed checkpoint, grid, time or placement")
    verify_implementation(run, meta["implementation_snapshot"])
    with np.load(run / "arrays.npz") as data:
        arrays, downstream = inspect(dict(data), plan["grid"])
    print(config["resolution"], device, rec["wall_s"], rec["performance"]["synchronized_step_seconds"],
          downstream, flush=True)
    return dict(**rec, arrays=arrays, downstream_max_Ey=downstream, source=meta["source"],
                backend=meta.get("meep_backend"), device=meta["device_name"])


def acquire(folder):
    folder.mkdir(exist_ok=True)
    worker = str(Path(interpreter("meep", "gpu")).absolute())
    identity = dict(protocol_sha256=slab.digest(PLAN), script_sha256=slab.digest(Path(__file__)),
                    worker_driver_sha256=slab.digest(Path(slab.__file__)))
    cases = []
    for case in json.loads(PLAN.read_bytes())["cases"]:
        config = dict(example3d().model_dump(), **case)
        records = []
        for i, device in enumerate(("cpu", "gpu", "gpu", "cpu")):
            home = folder / f"r{case['resolution']}-{i}"
            current = trial(home, dict(config, device=device), worker, identity)
            records.append(current)
            first = records[0]
            for key in ("versions", "source", "time_steps", "time_step_fs", "actual_duration_fs",
                        "implementation_snapshot", "field_shape"):
                if first[key] != current[key]:
                    raise ValueError("Changed " + key)
            current["exact"] = {k: v == first["arrays"][k] for k, v in current["arrays"].items()}
        cases.append(dict(config=config, trials=records, passed=all(all(r["exact"].values()) for r in records)))
    result = dict(**identity, cases=cases, passed=all(c["passed"] for c in cases))
    path = folder / "results.json"
    if not path.exists():
        write(path, result)
    if json.loads(path.read_bytes()) != result:
        raise ValueError("Changed study summary")
    bundle = folder / "volume.zip"
    if not bundle.exists():
        with bundle.open("xb") as out:
            study_bundle(dict(config, device="gpu"), folder / f"r{config['resolution']}-2/gpu", target=out)
    if not result["passed"]:
        raise SystemExit("Differences from the CPU volume. Inspect results.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    acquire(parser.parse_args().directory.absolute())
