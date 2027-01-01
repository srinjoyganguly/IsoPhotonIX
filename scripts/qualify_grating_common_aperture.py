"""Reintegrate two native grating meshes over precisely the same physical monitor footprints."""
import argparse
import json
from pathlib import Path

import numpy as np

from backend.dataset_catalog import required_report_bytes

from scripts.qualify_fiber_apertures import ROOT, sha

PROTOCOL = ROOT / "docs/verification/finite-fiber-common-aperture-protocol.json"


def limits(axis, step):
    np.testing.assert_allclose(np.diff(axis), step, atol=2e-12, rtol=0)
    return [float(axis[0] - step / 2), float(axis[-1] + step / 2)]


def overlap(axis, step, bounds):
    lo, hi = bounds
    widths = np.maximum(0, np.minimum(axis + step / 2, hi) - np.maximum(axis - step / 2, lo))
    np.testing.assert_allclose(widths.sum(), hi - lo, atol=2e-11, rtol=0)
    return widths


def projections(fields, bounds):
    axes = fields["axes"]
    dx = fields["step"]
    lx, ly, gy, gz = (overlap(a, dx, b) for a, b in zip(axes, bounds, strict=True))
    incident = np.einsum("fij,i,j->f", fields["flux"], lx, ly, dtype=np.float64)
    mode_power = np.einsum("fij,i,j->f", fields["norm"], gy, gz, dtype=np.float64)
    if np.any(incident <= 0) or np.any(mode_power <= 0):
        raise ValueError("The clipped illumination and guide must both carry positive power.")
    guide = np.einsum("fij,i,j->f", fields["guide"], gy, gz, dtype=np.complex128) / np.sqrt(mode_power * incident)
    reflected = np.einsum("fij,i,j->f", fields["return"], lx, ly, dtype=np.complex128) / incident
    return np.column_stack((reflected, guide))


def geometry(path, scored, cache):
    report = json.loads(required_report_bytes(path))
    case = next(c for c in scored if c["arrays_sha256"] == report["arrays_sha256"])
    if not report["passed"] or report["actual_device"] != "cuda:0":
        raise ValueError("Require a completed native CUDA acquisition.")
    archive = path.parent / report.get("arrays_file", "arrays.npz")
    if not archive.is_file():
        archive = cache / (report["arrays_sha256"] + ".npz")
    if sha(archive) != report["arrays_sha256"]:
        raise ValueError("Native archive failed its content digest.")
    m = report["settings"]
    dx = 1 / m["resolution"]
    center_z = .05 if m["geometry"] == "lumerical" else m["height"] / 2
    with np.load(archive) as f:
        # Cast before multiplying to decouple the integration from float32 accumulation.
        inc = f["ref_upper"].astype(np.complex128)
        delta = f["dev_upper"].astype(np.complex128) - inc
        p = f["dev_output"][:, :, 0].astype(np.complex128)
        e, h = (f["dev_mode_" + k].astype(np.complex128) for k in ("e", "h"))
        output = f["output_mode"]
        input_power = f["incident_power"]
        known_return = (f["reflected_fiber_mode"] if "reflected_fiber_mode" in f
                        else f["dev_reciprocal_return_history"][-1])
        known_power = f["coupling"]
        ny, nz = p.shape[-2:]
        y, z = f["dev_grid_y_um"], f["dev_grid_z_um"]
        sy = (len(y) - ny) // 2
        sz = int(np.argmin(abs(z - (center_z - nz * dx / 2 + dx / 2))))
        axes = [f["ref_upper_x_um"] - dx / 2, f["ref_upper_y_um"] - dx / 2,
                y[sy:sy + ny] - dx / 2, z[sz:sz + nz]]
    data = dict(axes=axes, step=dx, flux=-.5 * (inc[:, 0] * inc[:, 4].conj() - inc[:, 1] * inc[:, 3].conj()).real,
                norm=.5 * (e[:, 1] * h[:, 2].conj() - e[:, 2] * h[:, 1].conj()).real,
                guide=(p[:, 1] * h[:, 2].conj() - p[:, 2] * h[:, 1].conj()
                       - e[:, 1].conj() * p[:, 5] + e[:, 2].conj() * p[:, 4]) / 4,
                **{"return": (-delta[:, 0] * inc[:, 4] + delta[:, 1] * inc[:, 3]
                             + inc[:, 0] * delta[:, 4] - inc[:, 1] * delta[:, 3]) / 4})
    data["bounds"] = [limits(a, dx) for a in axes]
    raw = projections(data, data["bounds"])
    np.testing.assert_allclose(raw[:, 0], known_return, rtol=4e-6, atol=2e-8)
    np.testing.assert_allclose(raw[:, 1], output / np.sqrt(input_power), rtol=4e-6, atol=2e-7)
    np.testing.assert_allclose(abs(raw[:, 1]) ** 2, known_power, rtol=0, atol=1e-5)
    fixed = np.array(case["native_S11_S21_real"]) + 1j * np.array(case["native_S11_S21_imag"])
    if np.any(abs(raw) <= 1e-8):
        raise ValueError("A vanishing native coefficient cannot establish the published phase gauge.")
    rotation = fixed / raw
    np.testing.assert_allclose(abs(rotation), 1, rtol=0, atol=5e-5)
    data.update(case=case, fixed=fixed, rotation=rotation/abs(rotation))
    return data


def compare(left, right):
    coarse, fine = left["case"], right["case"]
    if (coarse["geometry"] != fine["geometry"] or coarse["material"] != fine["material"]
            or coarse["mesh"] >= fine["mesh"] or coarse["wavelength_um"] != fine["wavelength_um"]):
        raise ValueError("Require matched physical geometry, material and ordered native meshes.")
    common = [[max(l[0], r[0]), min(l[1], r[1])] for l, r in zip(left["bounds"], right["bounds"], strict=True)]
    entries = []
    for margin in (0, .05, .10):
        bounds = [[lo + margin, hi - margin] for lo, hi in common]
        clipped, comparisons = [], []
        for study in (left, right):
            s = projections(study, bounds) * study["rotation"]
            dp = abs(s[:, 1]) ** 2 - abs(study["fixed"][:, 1]) ** 2
            dr = abs(s[:, 0] - study["fixed"][:, 0])
            clipped.append(s)
            comparisons.append(dict(guide_power_change_pp=(100 * dp).tolist(), complex_return_change=dr.tolist(),
                                    insensitive=((abs(dp) <= .005) & (dr <= .001)).tolist()))
        a, b = clipped
        dp = abs(b[:, 1]) ** 2 - abs(a[:, 1]) ** 2
        dr = abs(b[:, 0] - a[:, 0])
        phase = np.angle(b * a.conj())
        valid = np.array(coarse["valid_bins"]) & fine["valid_bins"]
        amplitude_ok = valid.copy()
        eligible = valid[:, None] & (abs(a) >= .02) & (abs(b) >= .02)
        for case in (coarse, fine):
            eligible &= case["phase_qualified"]
            history = case["return_time_windows"]
            amplitude_ok &= False if history is None else history["amplitude_qualified"]
            eligible[:, 0] &= False if history is None else history["phase_qualified"]
        phases = [[float(value) if ok else None for value, ok in zip(row, mask)] for row, mask in zip(phase, eligible)]
        entries.append(dict(inset_each_edge_um=margin, common_bounds_um=bounds, per_mesh=comparisons,
                            guided_power_delta_pp=(100 * dp).tolist(), guided_power_pass=(valid & (abs(dp) <= .01)).tolist(),
                            s11_difference=dr.tolist(), s11_pass=[bool(d <= .005) if ok else None for d, ok in zip(dr, amplitude_ok)],
                            s11_s21_phase_delta_rad=phases, s11_s21_phase_pass=[[None if v is None else abs(v) <= .10 for v in row] for row in phases]))
    return dict(protocol_sha256=sha(PROTOCOL), geometry=coarse["geometry"], material=coarse["material"],
                meshes=[coarse["mesh"], fine["mesh"]], arrays_sha256=[coarse["arrays_sha256"], fine["arrays_sha256"]],
                wavelength_um=coarse["wavelength_um"], axis_order=["upper x", "upper y", "guide y", "guide z"],
                native_bounds_um=[left["bounds"], right["bounds"]], trials=entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs=2)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=ROOT / "datasets/calibration-arrays")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for h in (.05, 1/17):
        axis = np.arange(-93, 94) * h
        np.testing.assert_allclose(overlap(axis, h, [-1.123, 1.237]).sum(), 2.36, atol=1e-12)
    scored = json.loads(args.scores.read_bytes())["cases"]
    record = compare(*(geometry(p, scored, args.cache) for p in args.receipts))
    with args.output.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
