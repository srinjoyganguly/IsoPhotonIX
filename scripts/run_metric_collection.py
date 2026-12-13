"""Preflight or acquire the upper-plane aperture and fixed-aperture duration study."""
import argparse
import json
from pathlib import Path

from scripts.acquire_metric_study import acquire
from scripts.measure_finite_metric import make, sha
from scripts.metric_collection import STUDY, PROTOCOL, check_native, source_file
from scripts.metric_physical_study import provenance
from scripts.finite_metric_admission import PROTOCOL as BASE
from scripts.metric_native_checkpoint import durable_json


def preflight(root):
    from importlib.metadata import version
    import fdtdx
    if (version("fdtdx")!="0.6.3" or not Path(fdtdx.__file__).resolve().is_relative_to((root/"sdk").resolve())):
        raise RuntimeError("Require the pinned local rectilinear overlay")
    folder = root/"collection"
    result = dict(protocol_sha256=sha(PROTOCOL),stage={})
    for role in ("reference","device"):
        target,cfg,key,obj,arrays,meta,coords = make("tidy3d",20,role,"cpu","plan",study=STUDY)
        path,delta = check_native(root,meta,coords,host=True)
        if target.platform!="cpu":
            raise ValueError("Unexpected host placement")
        result["stage"][role] = dict(control_sha256=sha(path), added_cells=delta,
            x_min_um=coords["upper_x_edges_um"][0], metadata=meta)
        del cfg,key,obj,arrays
    folder.mkdir(parents=True,exist_ok=True)
    out = folder/"preflight.json"
    if out.exists():
        if json.loads(out.read_bytes())!=json.loads(json.dumps(result)):
            raise ValueError("Changed configuration")
    else:
        durable_json(out,result)
    print("Checked both roles",delta,"new cells along x",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--acquire",action="store_true")
    a=p.parse_args()
    root=a.root.resolve()
    if a.acquire:
        # The parent process does no JAX setup. Each NVIDIA child holds its own lock.
        plan=json.loads((root/"collection"/"preflight.json").read_bytes())
        expected=provenance(STUDY,BASE,sha)
        expected["worker_sha256"]=sha(Path(__file__).with_name("measure_finite_metric.py"))
        for role in ("reference","device"):
            row=plan["stage"][role]
            if (row["control_sha256"]!=sha(source_file(root,role))
                    or any(row["metadata"][k]!=v for k,v in expected.items())):
                raise ValueError("Stale preflight")
        acquire(root/"collection",STUDY)
    else:
        preflight(root)
