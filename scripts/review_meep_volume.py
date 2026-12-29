"""Certify all exported array bytes against fresh CPU workers, including both replays."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from backend.solver_environment import native_target_matches
from scripts import check_meep_volume as study
from scripts.check_meep_cuda_slab import digest


def verify(home):
    result = json.loads((home/"results.json").read_bytes())
    if (result["protocol_sha256"] != digest(study.PLAN)
            or result["script_sha256"] != digest(Path(study.__file__))
            or result["worker_driver_sha256"] != digest(Path(study.slab.__file__))):
        raise ValueError("Changed protocol or acquisition source")
    hashes = set()
    for case, declared in zip(result["cases"], json.loads(study.PLAN.read_bytes())["cases"], strict=True):
        config = dict(study.example3d().model_dump(), **declared)
        if config != case["config"]:
            raise ValueError("Off-protocol geometry")
        r = config["resolution"]
        ref = home/f"r{r}-0/cpu"
        for i, (trial, device) in enumerate(zip(case["trials"], ("cpu","gpu","gpu","cpu"), strict=True)):
            path = home/f"r{r}-{i}"/device
            for name, key in (("arrays.npz","arrays_sha256"), ("metadata.json","metadata_sha256")):
                if digest(path/name) != trial[key]:
                    raise ValueError("Changed worker output")
            if device == "gpu" and digest(path.parent/"board.csv") != trial["board_sha256"]:
                raise ValueError("Changed board observations")
            hashes.add(compare(ref,path,dict(config, device=device)))
    if len(hashes) != 1:
        raise ValueError("Different numerical source snapshots")
    exports = sorted((home/"export/output").iterdir())
    if len(exports) != 2:
        raise ValueError("Need both replay directories")
    checks = []
    for path in exports:
        record = json.loads((path/"reproduction-check.json").read_bytes())
        if (not all(record[k] is True for k in ("passed","all_arrays_exact","metadata_config_preserved",
                "actual_target_preserved","recorded_implementation_preserved","versions_match"))
                or compare(ref,path,dict(config,device="gpu")) not in hashes):
            raise ValueError("Replay did not reproduce the recorded study")
        meta = json.loads((path/"metadata.json").read_bytes())
        checks.append(dict(check_sha256=digest(path/"reproduction-check.json"),
                           arrays_sha256=digest(path/"arrays.npz"), backend=meta["meep_backend"],
                           steps=meta["time_steps"], actual_device=meta["actual_device"],
                           performance=meta["performance"], timings=meta["timings"]))
    return dict(**result, replay=checks, bundle_sha256=digest(home/"volume.zip"), review_sha256=digest(Path(__file__)))


def compare(ref, path, config):
    meta = json.loads((path/"metadata.json").read_bytes())
    if (meta["config"] != config or not native_target_matches(config,meta)
            or meta["implementation_snapshot"]["sha256"] != digest(path/"implementation.zip")):
        raise ValueError("Unexpected target or implementation")
    with np.load(ref/"arrays.npz") as a, np.load(path/"arrays.npz") as b:
        if set(a) != set(b) or set(a) != set(study.KEYS):
            raise ValueError("Different exports")
        for k in a:
            expected, observed = a[k], b[k]
            if (expected.dtype != observed.dtype or expected.shape != observed.shape
                    or not np.isfinite(observed).all()
                    or not np.array_equal(expected.ravel().view(np.uint8),observed.ravel().view(np.uint8))):
                raise ValueError(f"Different {k} in {path.name}")
    return meta["implementation_snapshot"]["sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    data = json.dumps(verify(args.directory), sort_keys=True, allow_nan=False, separators=(",",":")).encode()
    with args.output.open("xb") as out:
        out.write(gzip.compress(data,mtime=0))
