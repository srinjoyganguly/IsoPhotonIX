"""Predeclare phase predictions and verify both launches before the taper run."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import metric_axial30 as trial
from scripts.acquire_metric_study import acquire
from scripts.measure_finite_metric import make, sha
from scripts.metric_native_checkpoint import durable_json
from scripts.run_metric_transverse import overlay


def preflight(root):
    from scripts import measure_metric_taper_dispersion as model
    tap = model.settings("tidy3d",12)
    stages = {}
    for role in ("reference","device"):
        target,cfg,key,native,arrays,meta,coords = make("tidy3d",20,role,"cpu","plan",study=trial.STUDY)
        path = trial.check_native(root,meta,coords,host=True)
        if target.platform!="cpu":
            raise ValueError("Wrong host preflight platform")
        stages[role]=dict(control_sha256=sha(path),metadata=meta)
        print(role,meta["half_y_shape"],flush=True)
        del cfg,key,native,arrays
    with np.load(path.with_suffix(".npz")) as original:
        phase = [[model.model_phase(side["edges_x_um"],side["edges_z_um"],trial.DT*1e15,tap,1000*wave)
                  ["phase_rad"] for wave in coords["wavelength_um"]] for side in (original,coords)]
    change = np.subtract(phase[1],phase[0])
    print("Signed prediction, rad",change,flush=True)
    return dict(stages=stages,forecast_rad=change.tolist(), model_sha256=sha(Path(model.__file__)),
                preflight_sha256=sha(Path(__file__)), worker_sha256=sha(Path(make.__code__.co_filename)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--acquire",action="store_true")
    args=parser.parse_args()
    root=args.root.resolve()
    overlay(root)
    home=root/"axial30"
    home.mkdir(exist_ok=True)
    path=home/"preflight.json"
    if args.acquire:
        from scripts.finite_metric_admission import PROTOCOL
        from scripts.metric_physical_study import provenance
        plan=json.loads(path.read_bytes())
        expected=provenance(trial.STUDY,PROTOCOL,sha)
        if (plan["preflight_sha256"]!=sha(Path(__file__)) or
                plan["worker_sha256"]!=sha(Path(make.__code__.co_filename)) or
                plan["model_sha256"]!=sha(Path(__file__).with_name("measure_metric_taper_dispersion.py"))):
            raise ValueError("Changed axial forecast or worker")
        for role,entry in plan["stages"].items():
            if (entry["control_sha256"]!=sha(trial.control(root,role)) or
                    any(entry["metadata"][k]!=v for k,v in expected.items())):
                raise ValueError("Changed source study")
        acquire(home,trial.STUDY)
    else:
        record=json.loads(json.dumps(preflight(root)))
        if not path.exists():
            durable_json(path,record)
        if json.loads(path.read_bytes())!=record:
            raise ValueError("Different prior forecast")
