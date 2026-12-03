"""Compare physically distinct CPU and NVIDIA modal-source acquisitions at two observation windows."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_sheet_final_cycles import power
from scripts.review_sheet_two_band import ROOT, sha


def signed_error(actual, expected):
    absolute = np.linalg.norm((actual - expected).ravel())
    scale = np.linalg.norm(expected.ravel())
    if scale == 0:
        if absolute != 0:
            raise ValueError("The reference field is exactly zero while the device produced a signal.")
        return 0.
    return float(absolute / scale)


SIGNED = {"field", "fields", "raw_fields", "monitor_phasors", "modal_amplitudes",
          "receiver_mode_e", "receiver_mode_h", "receiver_neff", "receiver_basis_power"}


def review(data):
    cases = {}
    checks = {}
    run_ids = set()
    for name in ("r18-b2-positive", "r18-b2-positive-final10"):
        local = data / name
        nvidia = data / ("gpu-" + name)
        cpu_cfg, gpu_cfg = (json.loads((p / "config.json").read_bytes()) for p in (local, nvidia))
        cpu_cfg.pop("device")
        gpu_cfg.pop("device")
        if cpu_cfg != gpu_cfg:
            raise ValueError("CPU and GPU inputs differ in a physical control.")
        cpu, gpu = power(data, name), power(data, "gpu-" + name)
        clocks = [cpu["native_clock"], gpu["native_clock"]]
        if clocks[0]["platform"] != "cpu" or clocks[1]["platform"] != "gpu" or "3080 Ti" not in clocks[1]["device_kind"]:
            raise ValueError("The acquisition lacks the requested independently executed platform.")
        run_ids.update(c["acquisition_id"] for c in clocks)
        with np.load(local / "arrays.npz") as expected, np.load(nvidia / "arrays.npz") as measured:
            if set(expected.files) != set(measured.files):
                raise ValueError("The measured export inventories differ.")
            errors = {k: signed_error(measured[k], expected[k]) for k in sorted(SIGNED)}
            identical = {k: bool(np.array_equal(measured[k], expected[k])) for k in sorted(set(expected.files) - SIGNED)}
            plane_components = [[signed_error(measured["monitor_phasors"][i, j], expected["monitor_phasors"][i, j])
                                 for j in range(6)] for i in range(len(expected["monitor_x_um"]))]
            volume_components = [signed_error(measured["raw_fields"][j], expected["raw_fields"][j]) for j in range(3)]
        checks[name] = bool(all(c["cells"] == 629856 and c["steps"] == 1039 for c in clocks)
                            and clocks[0]["dt_seconds"] == clocks[1]["dt_seconds"]
                            and clocks[1]["cuda_event_elapsed_seconds"] > 0
                            and min(c["compile_seconds"] for c in clocks) > 0
                            and max(errors.values()) <= 1e-4 and all(identical.values())
                            and abs(gpu["phase_error_rad"]) <= .15 and min(gpu["native_fraction"]) >= .90)
        cases[name] = dict(cpu=cpu, gpu=gpu, signed_relative_l2=errors, exact_material_coordinates_and_clock=identical,
                           each_transverse_plane_ex_ey_ez_hx_hy_hz_relative_l2=plane_components,
                           native_volume_ex_ey_ez_relative_l2=volume_components)
    whole = cases["r18-b2-positive"]["gpu"]
    late = cases["r18-b2-positive-final10"]["gpu"]
    bias = abs(late["ratio"] - 1.)
    reduction = abs(whole["ratio"] - 1.) / max(bias, np.finfo(float).tiny)
    with np.load(data / "gpu-r18-b2-positive/arrays.npz") as a, np.load(data / "gpu-r18-b2-positive-final10/arrays.npz") as b:
        unchanged = {k: bool(np.array_equal(a[k], b[k])) for k in ("raw_epsilon", "raw_fields", "fields", "receiver_mode_e", "receiver_mode_h", "receiver_neff")}
    checks["four_distinct_native_acquisitions"] = len(run_ids) == 4
    checks["native_late_window"] = bool(late["window"]["independently_checked"] and bias <= .025
                                       and reduction >= 4 and all(unchanged.values()))
    return dict(cases=cases, cuda_volume_and_basis_unchanged=unchanged, gpu_power_bias_reduction=reduction,
                protocol_sha256=sha(ROOT / "docs/verification/guide-sheet-two-band-gpu-protocol.json"),
                method_sha256=sha(Path(__file__)), gates=checks, qualified=all(checks.values()),
                scope="Two registered real CPU/NVIDIA propagations per platform in a finite-height straight guide. Mode purity is conditional on the two selected guided bands.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = review(args.data)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["qualified"]:
        raise SystemExit("At least one predeclared native device or optical comparison remains open.")
