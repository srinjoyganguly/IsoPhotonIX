"""Compare measured Yee propagation, projected port phase and independent continuum indices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BANDS = ((-6., 6.), (-6., -2.), (-2., 2.), (2., 6.))


def fits(x, field, frequency, sign):
    """Fit each signed phasor independently, using adjacent unwrapped native samples."""
    results = []
    for a, b in BANDS:
        use = (x >= a - 1e-10) & (x <= b + 1e-10)
        v, coords = field[use], x[use]
        if len(v) < 12 or not np.all(np.isfinite(v)) or np.any(np.abs(v) < 1e-30):
            raise ValueError("The registered spatial interval has too few usable complex samples.")
        phase = np.unwrap(np.angle(v))
        slope, offset = np.polyfit(coords - coords.mean(), phase, 1)
        error = phase - (slope * (coords - coords.mean()) + offset)
        results.append(dict(index=float(slope / (sign * 2 * np.pi * frequency)),
                            rms_rad=float(np.sqrt(np.mean(error**2))),
                            min_to_max=float(np.min(abs(v)) / np.max(abs(v)))))
    return results


def check_stage(folder, mesh, name, fem):
    stem = folder / f"r{mesh}-{name}"
    info = json.loads(stem.with_suffix(".json").read_bytes())
    path = stem.with_suffix(".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["array_sha256"]:
        raise ValueError("The measured lead archive differs from its acquisition record.")
    with np.load(path, allow_pickle=False) as z:
        arrays = dict(z)
    x = arrays["x_um"]
    sign = info["direction"]
    channels = []
    for j, f in enumerate(arrays["frequency_per_um"]):
        electric = fits(x, arrays["late_Ey"][j], f, sign)
        magnetic = fits(x, arrays["late_Hz"][j], f, sign)
        index = electric[0]["index"]
        all_fits = electric + magnetic
        early = fits(x, arrays["Ey"][j], f, sign)
        observed = arrays["late_forward"][:, j]
        initial = arrays["forward"][:, j]
        port_eigen = arrays["late_port_index"][:, j]
        pairs = []
        for lo, hi in ((0, 1), (1, 2), (0, 2)):
            if sign < 0:
                lo, hi = hi, lo
            dx = arrays["port_x_um"][hi] - arrays["port_x_um"][lo]
            ratio = observed[hi] / observed[lo]
            delta = np.angle(ratio * np.exp(-1j * sign * 2 * np.pi * f * index * dx))
            window = np.angle(ratio / (initial[hi] / initial[lo]))
            pairs.append(dict(distance_um=float(abs(dx)), phase_error_rad=float(delta),
                              late_change_rad=float(window), power_ratio=float(abs(ratio)**2)))
        field_gate = (min(v["min_to_max"] for v in all_fits) >= .85
                      and max(v["rms_rad"] for v in all_fits) <= .05
                      and np.ptp([v["index"] for v in all_fits]) <= .003)
        port_gate = all(abs(p["phase_error_rad"]) <= .05 and abs(p["late_change_rad"]) <= .002
                        and abs(p["power_ratio"] - 1.) <= .02 for p in pairs)
        channels.append(dict(wavelength_um=float(1/f), Ey=electric, Hz=magnetic, port_pairs=pairs,
                             early_Ey_index=early[0]["index"], late_Ey_index=index,
                             embedded_port_indices=port_eigen.tolist(), independent_FEM_index=float(fem[j]),
                             measured_minus_port=float(index - np.mean(port_eigen)),
                             measured_minus_FEM=float(index - fem[j]),
                             max_backward_to_forward=float(max(abs(arrays["late_backward"][:, j] / observed))),
                             local_field_gate=bool(field_gate), signed_port_gate=port_gate))
    return dict(mesh=mesh, launch=name, settled=info["stage"]["settled"], total_steps=info["total_steps"],
                wall_seconds=info["wall_seconds"], model_sha256=info["model_sha256"],
                raw_sha256=info["array_sha256"], channels=channels)


def assess(folder, meshes):
    original = ROOT / "docs/verification/hierarchy-port-dispersion.json"
    protocol = ROOT / "docs/verification/hierarchy-travelling-phase-protocol.json"
    fem = json.loads(original.read_bytes())["independent_fem"]["fem-14-4.0"]
    stages, groups = [], {}
    for mesh in meshes:
        forward, reverse = [check_stage(folder, mesh, name, fem) for name in ("left_upper", "right_upper")]
        stages.extend((forward, reverse))
        checks = []
        for a, b in zip(forward["channels"], reverse["channels"], strict=True):
            if a["wavelength_um"] != b["wavelength_um"] or forward["model_sha256"] != reverse["model_sha256"]:
                raise ValueError("Paired directions must describe the same physical experiment.")
            diff = abs(a["late_Ey_index"] - b["late_Ey_index"])
            checks.append(dict(wavelength_um=a["wavelength_um"], opposite_direction_difference=diff,
                               qualified=(forward["settled"] and reverse["settled"] and diff <= .003
                                          and all(c["local_field_gate"] and c["signed_port_gate"] for c in (a,b)))))
        groups[mesh] = checks
    refinements = []
    for first, second in zip(meshes, meshes[1:]):
        earlier = next(v for v in stages if v["mesh"] == first and v["launch"] == "left_upper")
        later = next(v for v in stages if v["mesh"] == second and v["launch"] == "left_upper")
        for a, b in zip(earlier["channels"], later["channels"], strict=True):
            delta = 2 * np.pi * 19 * (b["late_Ey_index"] - a["late_Ey_index"]) / a["wavelength_um"]
            refinements.append(dict(meshes=[first, second], wavelength_um=a["wavelength_um"],
                                    signed_19um_phase_change_rad=float(delta), within_012_rad=abs(float(delta)) <= .12))
    return dict(schema="isophotonix-travelling-lead-phase-measurement-v1",
                protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
                independent_fem_record_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                spatial_intervals_um=BANDS, stages=stages, qualification=groups, mesh_change=refinements)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--meshes", type=int, choices=(16,20,28), nargs="+", default=[16,20])
    args = parser.parse_args()
    if args.meshes != sorted(set(args.meshes)):
        parser.error("Select unique meshes in ascending order.")
    with args.output.open("x") as handle:
        json.dump(assess(args.folder, args.meshes), handle, indent=2, allow_nan=False)
        handle.write("\n")
