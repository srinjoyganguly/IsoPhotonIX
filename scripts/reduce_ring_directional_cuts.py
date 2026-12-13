"""Measure first-pass direction from the two signed tangential E/H pairs on each cut."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.measure_ring_directional_cuts import ANGLES, PROTOCOL, ROOT, identity, sha, surfaces

WAVES = (1.55, 1.5500920771652973)
WINDOWS = [(h, d) for h in (14, 17, 20) for d in (-2, 0, 2)]
ORDERS = (23, 24, 25)
TIMES = ROOT/"docs/verification/ring-first-pass-arc.json.gz"


def flux(a, dx):
    """Normal +theta. Transverse coordinates are inward and upward, in that order."""
    return .5*dx**2 * np.sum((a[..., 0, :, :]*a[..., 3, :, :].conj()
                              - a[..., 1, :, :]*a[..., 2, :, :].conj()).real, axis=(-2, -1))


def split(slices, order):
    """Combine the flanking cuts only. Save the centre for an out-of-sample test."""
    left, right = slices[0], slices[2]
    phase = order*np.deg2rad(2)
    total = (right+left)/(2*np.cos(phase))
    difference = (right-left)/(2j*np.sin(phase))
    return np.stack(((total+difference)/2, (total-difference)/2))


def residual(central, fitted):
    terms = []
    for band in (slice(0, 2), slice(2, 4)):
        norm = np.linalg.norm(central[band])
        if not norm:
            raise ValueError("No field on the held-out plane")
        terms.append((np.linalg.norm(central[band]-fitted[band])/norm)**2)
    return float(np.sqrt(np.mean(terms)))


def weights(mode, dx):
    """Reciprocal forward/reverse projections onto the lossless bus mode, cropped locally."""
    power = flux(mode, dx)
    if power <= 0 or np.max(abs(mode.imag)) > 1e-4*np.max(abs(mode)):
        raise ValueError("Nonpositive or complex transverse basis")
    w = mode.real[[3, 2, 1, 0]].copy()*dx**2/(4*np.sqrt(power))
    w[[1, 2]] *= -1
    reverse = w.copy()
    reverse[2:] *= -1
    return np.array([w, reverse]).reshape(2, -1)


def window(t, centre, half, wave):
    u = abs((t-centre)/half)
    if centre-half < t[0] or centre+half > t[-1]:
        raise ValueError("Pulse window truncated by acquisition")
    taper = .5*(1+np.cos(np.pi*np.clip((u-.65)/.35, 0., 1.)))
    return taper*np.exp(2j*np.pi*t/wave)*(t[1]-t[0])


def fit_fields(slices, dx, order):
    angular = split(slices, order)
    powers = flux(angular, dx)
    total = float(abs(powers).sum())
    if total == 0:
        raise ValueError("Empty directional field")
    prediction = angular.sum(axis=0)
    held = residual(slices[1], prediction)
    direct = float(flux(slices[1], dx))
    error = float(abs(direct-flux(prediction, dx))/total)
    return dict(signed_flux=powers.tolist(), heldout_relative=held, relative_flux_error=error,
                sign_consistent=bool(powers[0] >= 0 and powers[1] <= 0),
                check=bool(held <= .15 and error <= .05))


def load_stage(data, mesh, role):
    parent = ROOT/f"datasets/ring-matched-r{mesh}"
    path = data/f"r{mesh}-{role}.json"
    row = json.loads(path.read_bytes())
    original = parent/f"r{mesh}-{role}-t1.npz"
    baseline = json.loads(original.with_suffix(".json").read_bytes())
    if (row["identity"] != identity(parent) or row["mesh"] != mesh or row["role"] != role
            or row["fields_sha256"] != sha(path.with_suffix(".npz"))
            or row["baseline_sha256"] != sha(original) or row["material_sha256"] != baseline["native"]["material_sha256"]
            or row["performance"]["platform"] != "gpu" or max(row["prefix_relative_l2"].values()) > 1e-4):
        raise ValueError("Wrong receipt, port replay or measurement")
    telemetry = [json.loads(file.read_bytes()) for file in data.glob(path.stem+"-*.telemetry.json")]
    timed, = (v for v in telemetry if v["stage_sha256"] == sha(path) and v["returncode"] == 0)
    row["wall_s"] = timed["wall_s"]
    row["peak_board_mib"] = max(v[1] for v in timed["samples"])
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        for k, a in surfaces(baseline["config"]["geometry"]).items():
            if not np.array_equal(f[k], a):
                raise ValueError("Different aperture or sampling lattice")
        for k, h in (baseline["basis_sha256"] | baseline["source_and_offsets_sha256"]).items():
            if hashlib.sha256(np.ascontiguousarray(f[k]).tobytes()).hexdigest() != h:
                raise ValueError("Source or basis mismatch: "+k)
        return row, {k:f[k] for k in ("cuts","time_um_c","projections","basis_E_0","basis_H_0","ui","zi")}


def incident(ref, wave):
    t = ref["time_um_c"]
    phasor = np.exp(2j*np.pi*t/wave)*(t[1]-t[0])
    f = (wave-1.55)/.03
    ports = ref["projections"][:, 0]
    inc = phasor @ ((1-f)*ports[:, 2, 0] + f*ports[:, 3, 0])
    if not abs(inc) > 0:
        raise ValueError("Missing incident normalization")
    return inc


def check_straight(ref, wave, dx, dual):
    t = ref["time_um_c"]
    phase = np.exp(2j*np.pi*t/wave)*(t[1]-t[0])
    forward = phase @ ref["cuts"][:, -1].reshape(len(t), -1)/incident(ref, wave)
    amps = dual @ forward
    net = float(flux(forward.reshape(ref["cuts"].shape[2:]), dx))
    share = float(abs(amps[1])**2/np.sum(abs(amps)**2))
    return dict(net=net, reverse_share=share, projected_power=(abs(amps)**2).tolist(),
                passed=bool(abs(net-1) <= .05 and share < .02))


def background_change(a, b):
    if abs(a) == 0 or abs(b) == 0:
        return None
    return abs(float(np.angle(a*b.conjugate())))


def phasespan(values):
    return float(np.max(abs(np.angle(np.outer(values, np.conj(values))))))


def measure_gate(t, fields, clean, uncorrected, envelope, centre, wave, dx, inc, sign, dual):
    """All windows use the same physical times for both directions and all three planes."""
    vectors = np.array([window(t, centre+d, h, wave) for h,d in WINDOWS])/inc
    sampled = (vectors @ fields.reshape(len(t),-1)).reshape(len(WINDOWS), *fields.shape[1:])
    coeff = vectors @ clean
    unsubtracted = vectors @ uncorrected
    rows = []
    for ((half, delta), surfaces_dft, both, original) in zip(WINDOWS, sampled, coeff, unsubtracted):
        pulse = envelope[:, sign]
        lo, hi = centre+delta-half, centre+delta+half
        peak = np.argmax(np.where((t >= lo) & (t <= hi), pulse, -1.))
        edge = float(np.interp([lo, hi],t,pulse).max()/pulse[peak])
        summary = [fit_fields(surfaces_dft, dx, m) for m in ORDERS]
        a = np.array([np.dot(dual[sign], split(surfaces_dft,m)[sign].ravel()) for m in ORDERS])
        rows.append(dict(half=half, offset=delta, peak_offset=float(t[peak]-centre), max_edge=edge,
                         packet=bool(edge <= .20 and abs(t[peak]-centre) <= 6),
                         net=float(flux(surfaces_dft[1], dx)),
                         overlap_ri=np.stack((both.real,both.imag),axis=1).tolist(),
                         angular_ri=np.stack((a.real,a.imag),axis=1).tolist(),
                         background_rad=background_change(both[sign], original[sign]), orders=summary))
    return rows


def basis(ref):
    i, k = ref["ui"], ref["zi"]
    e, h = ref["basis_E_0"][2], ref["basis_H_0"][2]
    return np.stack((e[1], e[2], h[1], h[2]))[:, i, :][:, :, k]


def extract(data, mesh):
    from scipy.signal import hilbert
    meta, ref = load_stage(data, mesh, "bottom-reference")
    info, dev = load_stage(data, mesh, "plus-half")
    times = json.loads(gzip.decompress(TIMES.read_bytes()))["meshes"]
    timing, = (item for item in times if item["mesh"] == mesh)
    if timing["reference_field_sha256"] != meta["baseline_sha256"] or timing["device_field_sha256"] != info["baseline_sha256"]:
        raise ValueError("Unrelated group-delay record")
    if meta["launch_sha256"] != info["launch_sha256"] or meta["source"] != info["source"]:
        raise ValueError("Unmatched straight field")
    t = ref["time_um_c"]
    if not np.array_equal(t, dev["time_um_c"]) or dev["cuts"].shape != ref["cuts"].shape:
        raise ValueError("Mismatched sampling")
    dx = 1/mesh
    dual = weights(basis(ref), dx)
    calibration = [check_straight(ref, w, dx, dual) for w in WAVES]
    if not all(v["passed"] for v in calibration):
        raise ValueError(f"Independent straight flux control failed: {calibration}")
    origin = timing["physical_arrival_centers_um_over_c"][0]
    ng = timing["group_index_from_straight"]
    passages = []
    for i, degree in enumerate(ANGLES):
        band = slice(3*i, 3*i+3)
        physical = dev["cuts"][:, band].astype(float)
        fields = physical - ref["cuts"][:, band]
        clean = fields[:, 1].reshape(len(t), -1) @ dual.T
        raw = physical[:, 1].reshape(len(t), -1) @ dual.T
        envelope = abs(hilbert(clean, axis=0))
        for sign, direction in enumerate(("ccw", "cw")):
            distance = ((1-2*sign)*int(degree+90)) % 360
            centre = origin + ng*3.1*np.deg2rad(distance)
            waves = []
            for wave in WAVES:
                rows = measure_gate(t, fields, clean, raw, envelope, centre, wave,
                                    dx, incident(ref, wave), sign, dual)
                waves.append(dict(wavelength_um=wave, windows=rows))
            passages.append(dict(angle_deg=int(degree), path=direction,
                                 centre_um_c=centre, waves=waves))
    return dict(mesh=mesh, stages=[meta, info], group_index=ng, mean_fsr_nm=timing["mean_fsr_nm"],
                straight=calibration, passages=passages)


def phasors(rows, key):
    a = np.asarray([v[key] for v in rows])
    return a[...,0] + 1j*a[...,1]


def summary(record):
    rows = []
    for event in record["passages"]:
        windows = event["waves"][1]["windows"]
        centre = windows[4]
        coeffs = phasors(windows, "overlap_ri")
        powers = abs(coeffs[4])**2
        checks = [o for w in windows for o in w["orders"]]
        rows.append(dict(angle=event["angle_deg"], path=event["path"],
                         ccw=float(powers[0]), cw=float(powers[1]), net=centre["net"],
                         packet_pass=sum(w["packet"] for w in windows),
                         vector_pass=sum(o["check"] for o in checks),
                         sign_pass=sum(o["sign_consistent"] for o in checks),
                         angular_flux=centre["orders"][1]["signed_flux"],
                         max_edge=max(w["max_edge"] for w in windows),
                         max_background_rad=max((w["background_rad"] for w in windows if w["background_rad"] is not None), default=None)))
    return rows


def arc_shifts(records):
    # Compare CCW phases at the same physical angles, avoiding wrapped offsets.
    # Opposite wave directions have separate arrival windows within one field record.
    period = np.mean([r["mean_fsr_nm"] for r in records])
    output = []
    for path in ("ccw", "cw"):
        for first, last in ((-90, 0), (0, 90), (-90, 90), (-45, 45), (45, 135),
                            (135, 225), (225, -45), (0, 180)):
            if path == "cw":
                first, last = last, first
            direction = 1 if path == "ccw" else -1
            if direction*(last+90) % 360 <= direction*(first+90) % 360:
                continue  # Crossing the launch would require a later passage at the end.
            for wi, wave in enumerate(WAVES):
                values = []
                good = True
                for record in records:
                    pairs = []
                    for a in (first, last):
                        entry, = (e for e in record["passages"] if e["path"] == path and e["angle_deg"] == a)
                        wins = entry["waves"][wi]["windows"]
                        good &= all(v["packet"] and v["background_rad"] is not None and v["background_rad"] <= .05 and
                                    all(o["check"] and o["sign_consistent"] for o in v["orders"]) for v in wins)
                        pairs.append(phasors(wins, "angular_ri"))
                    values.append(pairs[1] * pairs[0].conj())
                change = values[1] * values[0].conj()
                if not np.all(abs(change) > 0):
                    raise ValueError("No phase for zero directional amplitude")
                span = phasespan(change.ravel())
                arc = min(abs(last-first), 360-abs(last-first))
                shift = np.angle(change)*period*360/(arc*2*np.pi)
                output.append(dict(path=path, start=first, end=last, wavelength_um=wave,
                                   phase_span_rad=span, individual_window_tests_pass=bool(good and span <= .05),
                                   junction_endpoint=bool(first in (-90,90) or last in (-90,90)),
                                   repeated_arc_shift_nm=[float(shift.min()),float(shift.max())]))
    return output


def public_view(report):
    """Keep full signed projections and decision flags. Round public diagnostics only."""
    if isinstance(report, dict):
        return {name:public_view(value) for name,value in report.items()}
    if isinstance(report, list):
        return [public_view(item) for item in report]
    if isinstance(report, float):
        return float(format(report, ".8g"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    records = [extract(args.data, mesh) for mesh in (24,28)]
    report = dict(protocol_sha256=sha(PROTOCOL), reducer_sha256=sha(__file__),
                  previous_transit_sha256=sha(TIMES), records=records, shifts=arc_shifts(records),
                  interpretation="Directional first-pass diagnostics. Angular flux is signed CCW-positive. "
                  "Amplitudes use the incident-normalized straight TE basis. No qualified bend leakage floor, "
                  "new steady-state spectrum or unique scattering attribution.")
    raw = json.dumps(report, separators=(",",":"), allow_nan=False).encode()
    full = args.data/"directional-measurements.json.gz"
    full.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    public = public_view(report)
    public["full_precision_sha256"] = sha(full)
    public["display_precision"] = "8 significant figures. Decisions before rounding."
    for record, original in zip(public["records"], records):
        record["stages"] = original["stages"]
    text = json.dumps(public, separators=(",",":"), allow_nan=False).encode()
    args.out.write_bytes(gzip.compress(text, compresslevel=9, mtime=0))
    print(len(raw), args.out.stat().st_size)
    for record in records:
        print(record["mesh"], record["straight"])
        print(*summary(record), sep="\n")


if __name__ == "__main__":
    main()
