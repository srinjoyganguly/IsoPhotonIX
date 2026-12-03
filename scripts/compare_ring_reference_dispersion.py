"""Test straight-reference propagation as an explanation for the observed ring mesh shifts."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT, digest, key, read
from scripts.loaded_ring_x_spectra import WAVES, native, straight


RECEIPTS = {20: "ring-matched-wall-device.json", 24: "ring-matched-wall-r24-device.json", 28: "ring-r28-device.json"}


def inputs(path, mesh):
    ports = {}
    provenance = {}
    for name in ("bottom-reference", "top-reference"):
        rec, field = read(path, key(mesh, name))
        ports[name] = straight(native(path, mesh, name))
        provenance[name] = dict(acquisition_id=rec["native"]["performance"]["acquisition_id"], fields_sha256=digest(field))
    file = ROOT / "docs/verification" / RECEIPTS[mesh]
    peaks = json.loads(file.read_bytes())["all_three_peaks"]
    return ports, peaks, dict(optical_receipt_sha256=digest(file), straight_references=provenance)


def predict(first, second, start):
    select = (abs(WAVES-start) <= .012) & first["valid"] & second["valid"]
    wavelengths = WAVES[select]
    if len(wavelengths) < 25 or min(wavelengths) > start or max(wavelengths) < start:
        raise ValueError("Insufficient paired straight-guide bandwidth for the phase test.")
    record = []
    for before, after in zip(first["beta"][:, select], second["beta"][:, select]):
        if not np.all(np.diff(before) < 0) or not np.all(np.diff(after) < 0):
            raise ValueError("Measured reference beta is not monotonic over the registered interval.")
        target = np.interp(start, wavelengths, before)
        if not min(after) <= target <= max(after):
            raise ValueError("The target phase is not bracketed by measured straight reference data.")
        result = np.interp(target, after[::-1], wavelengths[::-1])
        record.append(dict(before_beta_per_um=target, after_beta_at_old_peak_per_um=np.interp(start, wavelengths, after),
                           predicted_wavelength_nm=1000*result, predicted_shift_nm=1000*(result-start)))
    return record


def run(roots):
    actual = {}
    provenance = {}
    for mesh, path in zip(RECEIPTS, roots):
        a, b, p = inputs(path, mesh)
        actual[mesh] = a, b
        provenance[str(mesh)] = p
    pairs = {}
    for old, new in ((20,24), (24,28), (20,28)):
        a, previous = actual[old]
        b, measured = actual[new]
        rows = []
        for old_peak, new_peak in zip(previous, measured):
            start = old_peak["wavelength_um"]
            end = new_peak["wavelength_um"]
            band = {k: predict(a[k], b[k], start) for k in a}
            means = [(v[-1]["predicted_wavelength_nm"]-1000*start) for v in band.values()]
            predicted = float(np.mean(means))
            rows.append(dict(previous_nm=start*1000, new_nm=end*1000, both_peak_windows_qualified=old_peak["qualified"] and new_peak["qualified"],
                             ring_shift_nm=1000*(end-start), measured_beta_profiles=band, mean_reference_shift_nm=predicted,
                             ring_minus_straight_prediction_nm=1000*(end-start)-predicted,
                             straight_only_within_ring_position_tolerance=bool(abs(1000*(end-start)-predicted)<=.30),
                             two_independent_bus_difference_nm=float(np.ptp(means))))
        pairs[f"r{old}_to_r{new}"] = rows
    return dict(source_sha256=digest(Path(__file__)), inputs=provenance, pairs=pairs,
                method="At each older measured ring maximum, retain its measured straight-guide propagation constant, then solve beta_new(lambda_new) = beta_old(lambda_old) directly on matched two-port pulses. Repeat independently for both buses and all three temporal windows. The 12 nm symmetric bracket contains no adjacent ring order.",
                scope="A postmeasurement diagnostic of the observed mesh shifts. The straight transfer is measured without a ring, bend or coupler and has no fitted coefficients. Any residual can include bend propagation, coupling, loaded line-shape and grid registration. Agreement alone cannot identify a unique cause.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("r20", "r24", "r28", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run((args.r20, args.r24, args.r28)), indent=2, allow_nan=False)+"\n")
