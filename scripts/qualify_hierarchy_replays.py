"""Audit two real four-port exports against their original fields, projections and checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def compare(original, current, actual_launch, serial_original, serial_replay):
    report = read(current/"signed-port-review.json")
    if report["matched_complex_samples"]!=48 or not report["unchanged_original"] or not report["all_stages_settled"]:
        raise ValueError("The normal full-wave export did not accept all 48 signed samples.")
    ports = report["input_ports"]
    fresh = []
    arrays = {}
    for launch in ports:
        native_receipt = launch+"-reference.json"
        changed_ref = (current/native_receipt).read_bytes() != (original/native_receipt).read_bytes()
        changed_dev = (current/(launch+".json")).read_bytes() != (original/(launch+".json")).read_bytes()
        if changed_ref!=changed_dev:
            raise ValueError("The two independently reacquired native stages cannot be attributed to one launch.")
        if changed_ref:
            fresh.append(launch)
        archive=launch+"-monitors.npz"
        with np.load(original/archive,allow_pickle=False) as a, np.load(current/archive,allow_pickle=False) as b:
            keys=["reference_E","reference_H"]+[f"port{i}_{c}" for i in range(1,5) for c in ("E","H")]
            for key in keys:
                if a[key].dtype!=b[key].dtype or a[key].shape!=b[key].shape or a[key].tobytes()!=b[key].tobytes():
                    raise ValueError("Native E/H changed at "+launch+" "+key)
            if launch==actual_launch:
                arrays={key:dict(shape=list(a[key].shape),dtype=str(a[key].dtype),
                           sha256=hashlib.sha256(a[key].tobytes()).hexdigest()) for key in keys}
    if fresh!=[actual_launch]:
        raise ValueError("The output did not independently reacquire the declared input.")
    measurement=read(current/(actual_launch+".json"))
    return dict(fresh_native_launch=actual_launch,restored_native_launches=[p for p in ports if p!=actual_launch],
                native_stage_steps={k:measurement[k]["steps"] for k in ("reference","device")},
                fresh_reference_and_device_wall_seconds=measurement["seconds"],fresh_field_identities=arrays,
                relative_replay_tolerance=1e-6,absolute_replay_tolerance=1e-9,
                verified_signed_samples=report["matched_complex_samples"],maximum_signed_error=report["maximum_signed_error"],
                original_inline_failures=report["legacy_inline_samples_outside_tolerance"],
                original_inline_worst_complex_difference=report["legacy_inline_maximum_signed_error"],
                first_fresh_process_projection_equal=all(a["s"]==b["s"] for a,b in zip(
                         serial_original["columns"],serial_replay["columns"],strict=True)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path);p.add_argument("scratch",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    raw=read(args.scratch/"reproject-hierarchy-original.json")
    notebook=read(args.scratch/"canonical-wave-notebook/independently-executed.ipynb")
    runs=[o for c in notebook["cells"] if c["cell_type"]=="code" for o in c.get("outputs",[])]
    if not runs or any(o["output_type"]=="error" for o in runs):
        raise ValueError("The unmodified export notebook failed to execute.")
    cases=[("full-wave-portable/native-python","right_upper","python"),
           ("canonical-wave-notebook/native-output","left_lower","notebook")]
    rows=[compare(args.original,args.scratch/name,launch,raw,read(args.scratch/f"reproject-hierarchy-{label}.json"))
          for name,launch,label in cases]
    output=dict(schema="isophotonix-portable-four-port-validation-v1",export_implementation="2108d2a",
                method="Each editable export had three native launch checkpoints and independently acquired one complete reference plus device. The initial and serial modal projections are separately measured. All phase and amplitude signs are retained.",
                python=rows[0],notebook=rows[1],executed_notebook_code_cells=sum(c["cell_type"]=="code" and c.get("execution_count") is not None for c in notebook["cells"]))
    with args.output.open("x") as f:
        json.dump(output,f,indent=2,allow_nan=False);f.write("\n")


if __name__=="__main__":
    main()
