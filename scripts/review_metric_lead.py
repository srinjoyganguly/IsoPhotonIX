"""Independent control replay and termination-sensitivity test for two axial meshes."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import check_metric_echo as echo, metric_lead as lead
from scripts.metric_native_checkpoint import sha


def first(times, values, limit):
    times, values = np.asarray(times, float), np.asarray(values)
    if (values.shape != times.shape or values.ndim != 1 or not len(values)
            or not np.isfinite(values).all() or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("Unexpected or missing samples")
    hits = np.flatnonzero(abs(values) > limit)
    return float(times[hits[0]]) if len(hits) else None


def arrival(times, before, after, guide):
    i, = np.flatnonzero(abs(np.asarray(times)-1200) <= .036+1e-9)
    rows = []
    for x, y, z in zip(before, after, guide, strict=True):
        diff = np.subtract(y, x)
        # First stored nonzero guide sample, not a resolved physical arrival.
        a = first(times, z, 0)
        b = first(times, diff, .005)
        delta = diff[-1]-diff[i]
        echo.check(delta, sum(np.diff(diff[i:])))
        rows.append(dict(first_nonzero_guide_fs=a, first_above_limit_fs=b,
                         difference_at_split=[diff[i].real, diff[i].imag],
                         change_after_split=[delta.real, delta.imag],
                         final_magnitude=float(abs(diff[-1]))))
    if len(rows) != 5:
        raise ValueError("Missing wavelength")
    return dict(split_fs=times[i], extra_vacuum_fs=12/.299792458, bins=rows)


def decision(original, shifted, wide, fine):
    def metrics(row):
        m = row["direct"]
        weak = m["weak_return"]
        value = np.array(m["complex_return_delta_magnitude"])
        mask = np.array(weak["amplitude_available"])
        passed = np.array(weak["amplitude_pass"])
        if (value.shape != (5,) or mask.shape != value.shape or mask.dtype != bool
                or not np.isfinite(value).all() or (value < 0).any()
                or not np.array_equal(passed, mask & (value <= .005))):
            raise ValueError("Inconsistent amplitude comparison")
        return value, mask, passed
    prior, available, passed = metrics(original)
    if not available.all() or passed.all():
        raise ValueError("Unexpected original decisions")
    moved, ok, after = metrics(shifted)
    a, use_a, _ = metrics(wide)
    b, use_b, _ = metrics(fine)
    large = (use_a & (a > .005)) | (use_b & (b > .005))
    return dict(original_miss=(~passed).tolist(), shifted_available=ok.tolist(),
                resolved=((~passed) & after & large).tolist(), within_pitch_large=large.tolist(),
                sufficient=bool((after & large)[~passed].all()))


def review(root):
    from scripts import review_metric_axial30 as method, run_metric_lead as worker
    worker.overlay(root)
    prior = method.prior
    plan = json.loads(lead.PROTOCOL.read_bytes())
    base, control, basis, coarse, delta, edges = method.controls(root)
    doc = lead.PROTOCOL.parent
    axial = echo.read(doc/"finite-fiber-axial30.json.gz", plan["axial30"])
    if base != echo.read(doc/"finite-fiber-collection.json.gz", plan["collection"]):
        raise ValueError("Wrong upper-wide baseline")
    times, forecast, vendor = axial["window_fs"], axial["prediction"]["forecast_rad"], base["vendor_power"]
    states, records, tests, ids = {}, {}, {}, set()
    for study, (name, module) in lead.GRID.items():
        report = base if module is lead.wide else axial
        plan_path = root/"lead"/(study+"-preflight.json")
        host = method.read(plan_path)
        parent = root/name/module.STUDY
        folder = root/"lead"/study
        raw_pair, histories = [], []
        for changed, location in enumerate((parent, folder)):
            path = location/"spectrum.json"
            stored = method.read(path)
            if (not changed and sha(path) != report["spectrum_sha256"]) or any((
                    stored["wavelength_um"] != base["wavelength_um"], stored["vendor_guide_power"] != vendor,
                    stored["receiver_sha256"] != method.array_sha(basis),
                    stored["commercial_reference_sha256"] != base["vendor_sha256"])):
                raise ValueError("Unexpected spectrum, reference or receiver")
            if changed and prior.reduce(location/"native", 20) != stored:
                raise ValueError("Independent reduction mismatch")
            pair = method.native_pair(location/"native", "tidy3d", 20, "gpu", "run", "mirror-y")
            clocks = {}
            for role, (m, f) in pair.items():
                np.testing.assert_array_equal(f["upper_y_edges_um"], edges)
                if m != stored["native"][role]:
                    raise ValueError("Wrong raw receipt")
                if changed:
                    lead.check_native(root, m, f)
                    pre = host[role]
                    if pre["sources"] != worker.inputs(root, study, role) or any(
                            m[k] != pre["metadata"][k] for k in ("epsilon_sha256", "worker_sha256",
                            "study_implementation_sha256", "study_dispatch_sha256", "protocol_sha256")):
                        raise ValueError("Acquisition differs from plan")
                    stamp = method.clock(location, role, m, horizons=lead.END_FS, protocol=lead.PROTOCOL)
                    stamp["intervals"] = [[r["start"], r["end"], r["sha256"], r["performance"]["acquisition_id"]]
                                           for r in m["performance"]["measured_windows"]]
                    if stamp["acquisition_id"] in ids:
                        raise ValueError("Duplicate acquisition")
                    ids.add(stamp["acquisition_id"])
                    clocks[role] = stamp
                    prior.check_duration(pair, basis, role, len(m["window_fs"]), m["duration"])
            anchor = prior.old_aperture_gauge(pair, delta)
            endpoint = prior.epoch(pair, basis, anchor, method.settle(pair, basis), coarse)
            if not changed:
                saved = axial["original" if module is lead.wide else "refined"]
                for k in ("s11", "s21"):
                    np.testing.assert_allclose(*[prior.crop.complex_history(q["spectrum"][k])
                                                  for q in (endpoint, saved)], atol=1.e-11, rtol=0)
                for k in ("guide_time_phase_qualified", "temporal_aperture_power_qualified", "phase_anchor_qualified"):
                    np.testing.assert_array_equal(endpoint[k], saved[k])
            histories.append(echo.histories(stored, anchor, endpoint, times))
            raw_pair.append(endpoint)
            del pair, f
        guide = prior.crop.complex_history(stored["spectrum"]["guide_history"]).T
        timing = arrival(times, *histories, guide)
        test = prior.contrast(*raw_pair)
        np.testing.assert_allclose(test["direct"]["complex_return_delta_magnitude"],
                                   [q["final_magnitude"] for q in timing["bins"]], rtol=0, atol=1.e-11)
        wall = folder/"acquisition-wall.json"
        if wall.exists() and method.read(wall)["spectrum_sha256"] != sha(path):
            raise ValueError("Inconsistent wall record")
        records[study] = dict(timing=clocks, preflight=sha(plan_path), spectrum=sha(path), arrival=timing,
                              acquisition=method.read(wall) if wall.exists() else None, shifted=endpoint)
        tests[study] = test
        states[study] = raw_pair
    original, shifted = [method.compare(*samples, vendor, forecast) for samples in zip(*states.values(), strict=True)]
    for key in ("power_pass", "phase_pass"):
        np.testing.assert_array_equal(original["joint"][key], axial["axial"]["joint"][key])
    if original["direct"]["weak_return"]["amplitude_pass"] != axial["axial"]["direct"]["weak_return"]["amplitude_pass"]:
        raise ValueError("Changed original return results")
    return dict(protocol=sha(lead.PROTOCOL), script=sha(Path(__file__)), records=records,
                wavelength_um=base["wavelength_um"], within_pitch=tests, shifted_axial=shifted,
                terminal_explanation=decision(original, shifted, *tests.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = review(args.root.resolve())
    print(result["terminal_explanation"])
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(result, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
