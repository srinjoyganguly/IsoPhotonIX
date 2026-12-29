"""Replay each signed orientation with the original Meep and FDFD gates."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile

import numpy as np

from scripts import assess_evanescent_meep as baseline
from scripts import measure_tir_rotation as run


def review(root):
    plan = json.loads(run.PLAN.read_bytes())
    ref = run.DOC/"native-tir-material-termination.json"
    audit = run.DOC/"fdfd-evanescent-audit.json"
    if run.sha(ref) != plan["reference"] or run.sha(audit) != plan["fdfd"]:
        raise ValueError("Changed reference.")
    previous = {(x["resolution_cells_per_um"], x["case"]): x["late"]
                for x in json.loads(ref.read_bytes())["rows"] if x["orientation"] == "forward"}
    output = dict(protocol=run.sha(run.PLAN), acquisition=run.sha(Path(run.__file__)),
                  reduction=run.sha(Path(__file__)), baseline=run.sha(Path(baseline.__file__)),
                  meep=run.mp.__version__, errors=["operator","scalar","ghost_prediction"],
                  stages=[], comparisons=[])
    for pose in run.POSES:
        folder = root/pose
        for m in (40,80):
            for case in run.KINDS:
                path = folder/f"{case}-{m}"
                if not (path/"metadata.json").is_file():
                    raise ValueError("Missing acquisition.")
                record = run.capture(root, pose, m, case)  # verifies checkpoint identity
                with np.load(path/"arrays.npz", allow_pickle=False) as data:
                    error = run.errors(case, data)
                    np.testing.assert_array_equal(error, record["errors"])
                    if len(data["owned"]) != {40:316, 80:634}[m]:
                        raise ValueError("Incomplete operator scan.")
                if (record["actual_dt_um_c"] != .5/m or record["maximum_bulk_epsilon_error"] != error[1]
                    or [w[:2] for w in record["windows"]] != [[2*m*t,t] for t in (107,147)]):
                    raise ValueError("Wrong scalar or time metadata.")
                output["stages"].append(dict(pose=pose, case=case, mesh=m, errors=error,
                    passed=[x<=1e-8 for x in error], sha=record["sha256"], windows=record["windows"],
                    peak_KiB=record["peak_KiB"]))
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            target = Path(tmp)/"control.json"
            baseline.main(folder, audit, target)
            controls = json.loads(target.read_bytes())["controls"]
            print("Disposable comparison", target.stat().st_blocks*512, target.stat().st_size)
        for c in controls:
            m, case, late = c["resolution_cells_per_um"], c["case"], c["windows"][-1]
            original = previous[m,case]
            amp = max(abs(complex(*late[k])-complex(*original[k])) for k in ("r","t"))
            power = max(abs(late[k]-original[k]) for k in ("R","T"))
            output["comparisons"].append(dict(pose=pose, mesh=m, case=case,
                amplitude_delta=amp, power_delta=power, same=amp<=.01 and power<=.005,
                gates=c["gates"], optics=c["optical_gates_pass"], qualified=c["qualified"],
                late={k:late[k] for k in ("r","t","R","T","max_complex_error_continuum")}))
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = review(args.root)
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(result, allow_nan=False, separators=(",",":")).encode(), mtime=0))
