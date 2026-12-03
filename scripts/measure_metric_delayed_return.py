"""Locate signed spectral increments and native chip Ey pulses on a fixed physical grid."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def complex_history(row):
    return np.asarray(row["real"], float) + 1j * np.asarray(row["imag"], float)


def clipped_widths(coordinates, lower, upper):
    """Nodal trapezoidal dual-cell lengths within the requested physical interval."""
    x = np.asarray(coordinates, float)
    if x.ndim != 1 or x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("Physical coordinates must be strictly increasing")
    midpoint = (x[1:] + x[:-1]) / 2
    left = np.r_[x[0], midpoint]
    right = np.r_[midpoint, x[-1]]
    return np.clip(np.minimum(right, upper) - np.maximum(left, lower), 0, None)


def chip_section(path):
    receipt = json.loads(path.read_text())
    source = path.with_suffix(".npz")
    if digest(source) != receipt["slice_sha256"]:
        raise ValueError("Native longitudinal slice integrity check failed")
    with np.load(source) as data:
        x, z = data["x_um"], data["z_um"]
        ey = data["Ey"].astype(float)
        left, right = float(receipt["guide_receiver_x_um"]), 0.0
        dx = clipped_widths(x, left, right)
        dz = clipped_widths(z, -0.35, 0.65)
        line_density = ey**2 @ dz
        distribution = dx * line_density
        if not 0 < distribution.sum() < np.inf:
            raise ValueError("Invalid chip Ey energy proxy")
        peaks = {}
        for span in (1.2, 2.4):
            valid = x[(x >= left + span / 2) & (x <= right - span / 2)]
            means = [line_density @ clipped_widths(x, ctr - span / 2, ctr + span / 2) / span for ctr in valid]
            peaks[str(span)] = float(valid[np.argmax(means)])
    return {"detector_time_fs": receipt["detector_sample_fs"], "raw_Ey_slice_sha256": receipt["slice_sha256"],
            "native_state_sha256": receipt["native_state_sha256"], "guide_plane_x_um": left,
            "chip_subdomain_xz_um": [[left, right], [-0.35, 0.65]], "native_y_um": receipt["native_y_um"],
            "Ey_squared_centroid_x_um": float(distribution @ x / np.sum(distribution)),
            "Ey_squared_peak_x_um_by_spatial_average_width_um": peaks}


def intervals(history, time):
    coefficients = complex_history(history)
    if coefficients.shape != (len(time), 5) or np.any(np.diff(time) <= 0):
        raise ValueError("Expected five registered wavelengths and increasing time windows")
    rate = np.abs(np.diff(coefficients, axis=0)) * (120.0 / np.diff(time))[:, None]
    return np.sqrt(np.mean(rate**2, axis=1))


def reduce_case(data, mesh, transient, baseline):
    case = f"tidy3d-{mesh}"
    native = data / "full-exact"
    receipt = native / f"tidy3d-mirror-y-{mesh}nm-device-run-gpu.json"
    spectrum = data / "portable-execution" / case / "spectrum.json"
    reference = native / f"tidy3d-mirror-y-{mesh}nm-reference-run-gpu.npz"
    source = json.loads(receipt.read_text())
    result = json.loads(spectrum.read_text())
    time = np.asarray(source["window_fs"])
    tmid = (time[:-1] + time[1:]) / 2
    s11 = intervals(result["spectrum"]["return_history"], time)
    s21 = intervals(result["spectrum"]["guide_history"], time)
    late = np.flatnonzero(tmid >= 1550)
    control = (tmid >= 1250) & (tmid <= 1550)
    if not late.size or control.sum() < 2:
        raise ValueError("The original horizon must contain the registered negative and late intervals")
    burst = int(late[np.argmax(s11[late])])
    guide = int(np.argmax(s21))
    with np.load(reference) as arh:
        # Each snapshot includes the accumulated scalar detector buffer. Future samples are zero.
        energy = arh["energy_history"][-1]
        arrival = float(arh["energy_time_fs"][np.argmax(energy)])
    double_pass = 2 * tmid[guide] - arrival
    ratio = float(s11[burst] / np.median(s11[control]))
    sections = sorted((chip_section(p) for p in transient.glob(f"tidy3d-{mesh}nm-device-*.json")),
                      key=lambda v: v["detector_time_fs"])
    if len(sections) != 2:
        raise ValueError("Expected independently captured 360 and 600 fs native Ey snapshots")
    dx = sections[1]["Ey_squared_centroid_x_um"] - sections[0]["Ey_squared_centroid_x_um"]
    dt = sections[1]["detector_time_fs"] - sections[0]["detector_time_fs"]
    illum_file = data / "portable-execution" / case / "illumination.json"
    illumination = json.loads(illum_file.read_bytes())
    if illumination["source_sha256"]!=digest(reference):
        raise ValueError("Different incident field in aperture-normalization control")
    fraction = np.asarray(illumination["analytic_native_monitor_to_nominal_flux"])
    guide_power = np.asarray(result["native_power"])
    beam = {"native_aperture_to_nominal_analytic_flux":fraction.tolist(),
            "nominal_minus_native_normalization_pp":(100*guide_power*(fraction-1)).tolist(),
            "nominal_denominator_sensitivity_guide_power":(guide_power*fraction).tolist(),
            "quadrature_32_to_64_relative":illumination["nominal_32_to_64_point_quadrature_relative"],
            "scope":"Shows how much the finite-aperture result changes if a complete nominal Gaussian is used as its input denominator. Neither vendor normalization nor the native reported powers have been altered."}
    return {"mesh_nm": mesh, "beam_aperture_control":beam, "sources_sha256": {"device_receipt": digest(receipt), "spectrum": digest(spectrum),
            "reference_raw": digest(reference)}, "wavelength_um": result["wavelength_um"],
            "interval_midpoint_fs": tmid.tolist(), "guide_S21_increment_RMS_per_120fs": s21.tolist(),
            "return_S11_increment_RMS_per_120fs": s11.tolist(), "primary_guide_interval_midpoint_fs": float(tmid[guide]),
            "reference_domain_energy_peak_fs": arrival, "expected_double_pass_fs": float(double_pass),
            "late_return_interval_midpoint_fs": float(tmid[burst]), "late_to_quiet_increment_ratio": ratio,
            "passes_threefold_late_to_quiet_ratio": ratio >= 3,
            "passes_estimated_double_pass_within_240fs": bool(abs(tmid[burst] - double_pass) <= 240),
            "same_late_interval_across_meshes_within_240fs": None if baseline is None else bool(abs(tmid[burst] - baseline) <= 240),
            "physical_sections": sections, "Ey_squared_centroid_displacement_um": dx, "centroid_interval_fs": dt,
            "centroid_mean_signed_velocity_um_per_fs": dx / dt,
            "caveat": "Ey squared on one chip-interior plane is a pulse-location proxy. Its centroid is not a full-field group-index or flux measurement. The 120 fs intervals average cumulative complex spectral increments, independently across the five frequencies."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--meshes", nargs="+", type=int, choices=(40, 20), default=(40, 20))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.meshes[0] != 40:
        parser.error("Evaluate the exploratory 40 nm mesh first")
    cases = []
    for mesh in args.meshes:
        baseline = cases[0]["late_return_interval_midpoint_fs"] if cases else None
        cases.append(reduce_case(args.data, mesh, args.data / "transient", baseline))
    payload = {"registration": "docs/verification/finite-fiber-delayed-return-protocol.json", "cases": cases,
               "limits": "A recurrent late return does not identify a termination, internal reflection or boundary artifact. A controlled far-end displacement and adequate acquisition duration remain necessary to distinguish these origins."}
    if len(cases)==2:
        measured=abs(cases[1]["late_return_interval_midpoint_fs"]-cases[0]["late_return_interval_midpoint_fs"])
        payload["holdout"]={"observed_late_shift_fs":measured,
            "preregistered_limit_fs":240.,"signed_excess_fs":measured-240.,
            "passed":bool(cases[1]["same_late_interval_across_meshes_within_240fs"] and all(
                s["passes_threefold_late_to_quiet_ratio"] and s["passes_estimated_double_pass_within_240fs"] for s in cases)),
            "interpretation":"The threshold is applied to actual physical sampling times. Compare the signed excess with the native time steps and the 120 fs observation width; maintain the preregistered Boolean result."}
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
