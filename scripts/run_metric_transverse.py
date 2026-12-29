"""Check native illumination and detector placement before GPU acquisition."""
import argparse
import json
from pathlib import Path

from scripts import metric_transverse as trial
from scripts.acquire_metric_study import acquire
from scripts.measure_finite_metric import make, sha
from scripts.metric_native_checkpoint import durable_json


def overlay(root):
    from importlib.metadata import version
    import fdtdx
    if version("fdtdx")!="0.6.3" or not Path(fdtdx.__file__).resolve().is_relative_to(root/"sdk"):
        raise RuntimeError("Use the pinned FDTDX overlay")


def preflight(root):
    overlay(root)
    plan = {}
    for role in ("reference","device"):
        target,cfg,key,native,arrays,meta,coords = make("tidy3d",20,role,"cpu","plan",study=trial.STUDY)
        path = trial.check_native(root,meta,coords,host=True)
        if target.platform!="cpu":
            raise ValueError("Wrong preflight platform")
        plan[role]=dict(control_sha256=sha(path),metadata=meta)
        print(role,meta["half_y_shape"],coords["upper_y_edges_um"][[0,-1]],flush=True)
        del cfg,key,native,arrays
    return json.loads(json.dumps(plan))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--acquire",action="store_true")
    p.add_argument("--sheet",action="store_true")
    args=p.parse_args()
    if args.sheet:
        from scripts import metric_sheet as trial
    root=args.root.resolve()
    folder=root/("sheet" if args.sheet else "transverse")
    folder.mkdir(exist_ok=True)
    path=folder/"preflight.json"
    if args.acquire:
        # Keep CUDA setup in the locked children. Bind both inputs before admission.
        from scripts.finite_metric_admission import PROTOCOL
        from scripts.metric_physical_study import provenance
        overlay(root)
        plan=json.loads(path.read_bytes())
        expected=provenance(trial.STUDY,PROTOCOL,sha)
        expected["worker_sha256"]=sha(Path(__file__).with_name("measure_finite_metric.py"))
        for role in ("reference","device"):
            entry=plan[role]
            if (entry["control_sha256"]!=sha(trial.control(root,role)) or
                    any(entry["metadata"][k]!=v for k,v in expected.items())):
                raise ValueError("Re-run CPU preflight for this revision")
        acquire(folder,trial.STUDY)
    else:
        plan=preflight(root)
        if path.exists():
            if json.loads(path.read_bytes())!=plan:
                raise ValueError("Preflight changed")
        else:
            durable_json(path,plan)
