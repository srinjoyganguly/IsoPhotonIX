"""Review a spatial phase control without correcting any observed port."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import metric_split as trial, run_metric_split as job
from scripts import review_metric_axial30 as check, review_metric_axial35 as previous
from scripts.check_metric_echo import components, read
from scripts.metric_native_checkpoint import sha

HOST = "31928b0b2966992d2d3f40f3cea70217b7ed02bfd7ca3c3273e07665d74bfdf2"


def flags(sequence):
    v = np.asarray(sequence)
    if v.shape != (5,) or v.dtype != bool:
        raise ValueError("Five boolean decisions required")
    return v


def assess(before, after, comparison):
    """Require both readouts, the full complex gate and all above-floor phases."""
    ok = np.ones(5, dtype=bool)
    for kind in ("direct", "common_20nm"):
        row = comparison[kind]
        for key in ("power_available", "power_pass", "phase_available", "phase_pass"):
            ok &= flags(row[key])
        ok &= flags(row["prediction"]["passed"])
        phi = row['guide_phase_delta_rad' if kind == 'direct' else 'phase_delta_rad']
        for values, limit in ((row['power_delta_pp'], 1.), (phi, .10), (row['prediction']['residual_rad'], .10)):
            v = np.asarray(values, dtype=float)
            if v.shape != (5,):
                raise ValueError('Five contrasts required')
            ok &= np.isfinite(v) & (abs(v) <= limit)
    a, b = [trial.control.column(components(d["spectrum"]["s11"])) for d in (before, after)]
    delta = abs(a-b)
    np.testing.assert_allclose(delta, comparison["direct"]["complex_return_delta_magnitude"], rtol=0, atol=1e-12)
    r = comparison["direct"]["weak_return"]
    required = np.minimum(abs(a), abs(b)) >= .02
    angle = np.angle(b*a.conj())
    passed = flags(r["amplitude_available"]) & flags(r["amplitude_pass"]) & (delta <= .005)
    valid = flags(r["phase_available"])
    if np.any(valid & ~required):
        raise ValueError("Phase below the registered floor")
    passed &= ~required | (valid & flags(r["phase_pass"]) & (abs(angle) <= .10))
    return dict(return_phase_required=required.tolist(), guide_pass=ok.tolist(),
                return_pass=passed.tolist(), together=(ok & passed).tolist(),
                all_five=bool(np.all(ok & passed)), unchanged35_rms=float(np.linalg.norm(delta)/np.sqrt(5)))


def reconstruct(root, folder, host):
    report, original, basis, coarse, delta, edges = check.controls(root)
    stored = check.read(folder/"spectrum.json")
    c = check.prior
    if (stored != c.reduce(folder/"native", 20) or stored["receiver_sha256"] != check.array_sha(basis)
            or stored["commercial_reference_sha256"] != report["vendor_sha256"]
            or stored["wavelength_um"] != report["wavelength_um"] or stored["vendor_guide_power"] != report["vendor_power"]):
        raise ValueError("Different spectrum, receiver, reference or wavelengths")
    pair = check.native_pair(folder/"native", "tidy3d", 20, "gpu", "run", "mirror-y")
    clocks = {}
    for role, (m, f) in pair.items():
        np.testing.assert_array_equal(f["upper_y_edges_um"], edges)
        pre = host["stages"][role]
        if (sha(trial.check_native(root, m, f)) != pre["control"] or m != stored["native"][role]
                or any(m[k] != pre["metadata"][k] for k in ("epsilon_sha256", "worker_sha256",
                       "study_implementation_sha256", "study_dispatch_sha256", "protocol_sha256"))):
            raise ValueError("Different acquisition")
        clk = check.clock(folder, role, m, horizons=trial.END_FS, protocol=trial.PROTOCOL)
        clk["windows"] = [[w["start"], w["end"], w["sha256"], w["performance"]["acquisition_id"]]
                          for w in m["performance"]["measured_windows"]]
        clocks[role] = clk
        c.check_duration(pair, basis, role, len(m["window_fs"]), m["duration"])
    ids = {clk["acquisition_id"] for clk in clocks.values()}
    if len(ids) != 2 or not all(ids):
        raise ValueError("Missing or repeated acquisition")
    anchor = c.old_aperture_gauge(pair, delta)
    endpoint = c.epoch(pair, basis, anchor, check.settle(pair, basis), coarse)
    ratio = check.gauge(stored)/check.gauge({"common_physical_planes": anchor})
    for k, power in (("s11", 2), ("s21", 1)):
        np.testing.assert_allclose(components(endpoint["spectrum"][k]),
                                   np.asarray(components(stored["spectrum"][k]))*ratio**power, atol=1.e-11, rtol=0)
    return report, original, endpoint, anchor, clocks


def review(root, replay):
    """The independent replay must be generated in the original registry."""
    path = root/"split/preflight.json"
    if sha(path) != HOST:
        raise ValueError("CPU registration differs")
    host = job.verify(root, path, job.inputs(root))
    pred, plan = map(check.read, (trial.FORECAST, trial.PROTOCOL))
    uniform = read(replay, plan["axial35"])
    old = read(trial.base.PROTOCOL.with_name("finite-fiber-axial30.json.gz"), plan["axial30"])
    folder = path.parent/trial.STUDY
    report, original, result, anchor, clocks = reconstruct(root, folder, host)
    vendor = report["vendor_power"]
    for k in ("s11", "s21"):
        np.testing.assert_allclose(components(original["spectrum"][k]), components(old["original"]["spectrum"][k]),
                                   atol=1e-11, rtol=0)
    if uniform["held_out"]["spectrum"]["s11"] != pred["unchanged35"]:
        raise ValueError("Changed 35 nm measurement")
    first = check.compare(original, result, vendor, pred["phase_split"])
    step = np.subtract(pred["phase30"], pred["phase_split"]).tolist()
    last = check.compare(result, old["refined"], vendor, step)
    main = check.compare(uniform["held_out"], result, vendor, pred["split_minus_35"])
    return dict(plan=sha(trial.PROTOCOL), host=HOST, code=sha(Path(__file__)), forecast=job.FORECAST,
                replay=sha(replay), spectrum=sha(folder/"spectrum.json"), clocks=clocks, anchor=anchor,
                wavelength_um=report["wavelength_um"], split=result, from35=main,
                decision=assess(uniform["held_out"], result, main), from40=first, to30=last,
                reflection=previous.discriminate(result, pred, first, last))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("replay", type=Path, help="Fresh review_metric_axial35 output")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report = review(a.root.resolve(), a.replay)
    with a.output.open("xb") as f:
        f.write(gzip.compress(json.dumps(report, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    print(report["decision"])
