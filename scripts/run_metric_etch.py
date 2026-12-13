"""Acquire two admitted GPU pairs with matched physical windows for the etch control."""
import argparse
import math
from pathlib import Path

from scripts.acquire_metric_study import acquire
from scripts.check_metric_etch import axial_inputs, read
from scripts.measure_finite_metric import sha
from scripts.metric_etch_refinement import CONTROL, DT, END_FS, PROTOCOL, REFINED, STUDIES


def verify_plan(root, path, *, replay=False):
    axial_inputs(root)
    check = read(path)
    protocol = read(PROTOCOL)
    if check["protocol_sha256"] != sha(PROTOCOL) or protocol["time_step_s"] != DT:
        raise ValueError("Stale etch registration")
    cases = check["study"]
    expected = sha(Path(__file__).with_name("measure_finite_metric.py"))
    # Reanalysis of the published vertical pair uses its original worker only.
    # Fresh launches always require a matching current preflight.
    if replay:
        published = read(PROTOCOL.with_name("finite-fiber-etch-z.json"))
        if sha(path)==published["preflight_sha256"]:
            expected = published["worker_sha256"]
    for study, name in zip(STUDIES, ("control", "refined"), strict=True):
        record = cases[study]
        if (record["worker_sha256"] != expected
                or record["dt_seconds"] != DT or not 0 < record["courant_factor"] <= .96
                or record["half_y_shape"] != protocol[name+"_half_y_shape"]):
            raise ValueError("Unregistered worker, time step or shape")
    for key in ("source_eh_sha256", "source_delay_host_sha256", "exterior_sha256", "upper_um", "output_x_um"):
        if cases[CONTROL][key] != cases[REFINED][key]:
            raise ValueError("Preflight changed "+key)
    return cases


def verify_native(study, record, role, stage):
    if (stage["protocol_sha256"] != sha(PROTOCOL) or stage["physical_study"] != study
            or stage["role"] != role or stage["requested_target"] != "gpu"
            or stage["performance"]["platform"] != "gpu" or stage["performance"]["device"] != stage["actual_execution_device"]
            or stage["executed_steps"] != math.ceil(END_FS[role]*1e-15/DT)
            or stage["performance"]["cuda_event_elapsed_seconds"] <= 0):
        raise ValueError("Incorrect registered study, role, hardware or duration")
    keys = ("half_y_shape", "courant_factor", "dt_seconds", "source_eh_sha256", "worker_sha256")
    if role == "device":
        keys += ("epsilon_sha256",)
    if any(stage[key] != record[key] for key in keys):
        raise ValueError("The native GPU stage differs from the preflight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    preflight = verify_plan(args.baseline, args.folder / "preflight.json")
    for study in STUDIES:
        print("Acquiring", study, flush=True)
        acquire(args.folder.resolve(), study)
        dataset = read(args.folder / study / "spectrum.json")
        for role, stage in dataset["native"].items():
            verify_native(study, preflight[study], role, stage)
        print(study, "duration checks", [m["duration"]["qualified"] for m in dataset["native"].values()], flush=True)
