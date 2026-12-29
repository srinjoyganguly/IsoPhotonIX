"""Compare the registered west cut with a wider cut and a closed receiver.

Run with python -m scripts.review_ring_box datasets/ring-box docs/verification/ring-box.json.gz
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import measure_ring_box as box
from scripts import reduce_ring_arm as arm

fit, sha, WINDOWS = arm.fit, arm.sha, arm.WINDOWS
FACES = ["-x", "+x", "-y", "+y", "-z", "+z"]
OUTPUT = box.RULE.with_name("ring-box.json.gz")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-15, equal_nan=False)


def grid_check(grid, old):
    xyz = grid["xyz_grid"]
    # Normal from neighbouring pixels independent of the component labels.
    normal = np.cross(xyz[:, 1, 0]-xyz[:, 0, 0], xyz[:, 0, 1]-xyz[:, 0, 0])
    expected = np.vstack([(-v, v) for v in np.eye(3)])
    close(normal, np.vstack([expected, expected[2]]))
    i, j = grid["axes"].T
    close(np.cross(np.eye(3)[i], np.eye(3)[j]), normal)
    (a, b), (c, d) = grid["crop"]
    np.testing.assert_allclose(xyz[6, a:b, c:d], old[4], atol=1e-12, rtol=0)
    return slice(a, b), slice(c, d)


def telemetry(path, rec, old):
    digest = sha(path)
    events = [(f, json.loads(f.read_bytes())) for f in path.parent.glob(path.stem+"-*.telemetry.json")]
    (file, event), = [(f, e) for f, e in events if e["stage_sha256"] == digest and e["returncode"] == 0]
    samples = np.asarray(event["samples"])
    wall = event["wall_s"]
    p, admission = rec["performance"], rec["admission"]
    for key in ("platform", "device", "device_kind", "grid_shape", "cells", "spacing_um",
                "pml_cells", "steps", "dt_seconds", "simulated_time_fs"):
        require(p[key] == old["performance"][key], "Changed platform, grid or clock")
    require(p["device"] == admission["selected_device"] == "cuda:0"
            and p["device_kind"] == admission["device_kind"] and "NVIDIA" in p["device_kind"]
            and admission["available_at_launch_mib"] >= rec["reserve_mib"]
            and p["acquisition_id"] and 0 < p["cuda_event_elapsed_seconds"] <= wall
            and not event["errors"] and samples.size and np.isfinite(samples).all()
            and event["fields"][:2] == ["wall_seconds", "memory_used_MiB"]
            and 0 <= samples[0, 0] <= samples[-1, 0] <= wall and np.all(np.diff(samples[:, 0]) > 0)
            and samples[:, 1].min() > 0, "Invalid CUDA or board evidence")
    log = file.with_suffix("").with_suffix(".log")
    return dict(role=rec["role"], acquisition_id=p["acquisition_id"], receipt_sha256=digest,
                fields_sha256=rec["fields_sha256"], material_sha256=rec["material_sha256"],
                telemetry_sha256=sha(file), log_sha256=sha(log), board_samples=len(samples),
                board_peak_mib=float(samples[:, 1].max()), worker_wall_seconds=wall,
                cuda_event_elapsed_seconds=p["cuda_event_elapsed_seconds"], steps=p["steps"],
                cuda_allocation_failures=log.read_bytes().count(b"CUDA_ERROR_OUT_OF_MEMORY"))


def capture(data, saved, grid, launch, identity):
    m, role = saved["mesh"], saved["role"]
    old, raw = arm.stage(data.with_name("ring-arm"), m, role)
    require(old == saved, "Arm record changed")
    path = data/f"r{m}-{role}.json"
    rec = json.loads(path.read_bytes())
    npz = path.with_suffix(".npz")
    for key in ("mesh", "role", "geometry", "source", "launch_sha256", "material_sha256", "operator", "versions"):
        require(rec[key] == saved[key], f"Changed {key}")
    require(rec["identity"] == identity and sha(launch) == rec["launch_sha256"]
            and sha(npz) == rec["fields_sha256"], "Changed measurement, launch or fields")
    info = telemetry(path, rec, old)
    u, v = grid_check(grid, raw["xyz_grid"])
    with np.load(npz) as f, np.load(launch) as src:
        for k, value in grid.items():
            np.testing.assert_array_equal(f[k], value)
        for k, digest in rec["source"].items():
            require(hashlib.sha256(f[k].tobytes()).hexdigest() == digest, "Source hash")
            np.testing.assert_array_equal(f[k], src[k])
        for k in ("time_um_c", "basis_E_0", "basis_H_0", "projections"):
            np.testing.assert_array_equal(f[k], raw[k])
        with np.load(npz.parent.with_name("ring-arm")/npz.name) as prior:
            keys = ["permittivity_midplane", "permittivity_cross_section", "inverse_xy_midplane"]
            if role != "straight":
                keys.append("reciprocal_links_midplane")
            for k in keys:
                np.testing.assert_array_equal(f[k], prior[k])
        cuts = f["cuts"]
    n = round(m*1.75)
    require(cuts.shape == (len(raw["time_um_c"]), 7, 4, n, n) and np.isfinite(cuts).all()
            and np.any(cuts, axis=(0, 2, 3, 4)).all(), "Invalid receiver")
    triplet = raw.pop("cuts")[:, 3:6].astype(float)
    err = np.linalg.norm(cuts[:, 6, :, u, v]-triplet[:, 1])/np.linalg.norm(triplet[:, 1])
    require(err <= 1e-6, "Changed matched samples")
    info.update(crop_relative=float(err))
    return info, raw, cuts, triplet


def transform(weights, cuts):
    # Transform each run separately, before straight-field subtraction.
    out = np.empty((len(weights), *cuts.shape[1:]), dtype=complex)
    for i in range(cuts.shape[1]):
        a = cuts[:, i].astype(float).reshape(len(cuts), -1)
        out[:, i] = (weights.real@a + 1j*(weights.imag@a)).reshape(out[:, i].shape)
    return out


def powers(a, b, m):
    opened, loaded = fit.flux(a, 1/m), fit.flux(b, 1/m)
    change = loaded-opened
    # Recompute directly from sum and difference fields with real dot products.
    mid, diff = (b+a)/2, b-a
    def mixed(x, y):
        def dot(i, j):
            return (x[..., i, :, :]*y[..., j, :, :]).sum(axis=(-2, -1))
        return dot(0, 3)-dot(1, 2)
    alt = sum(mixed(x.real, y.real)+mixed(x.imag, y.imag)
              for x, y in ((mid, diff), (diff, mid)))/(2*m*m)
    close(change, alt)
    return opened, loaded, change


def aperture(a, b, m):
    opened, loaded, change = map(float, powers(a, b, m))
    require(loaded != 0, "Zero loaded power")
    error = fit.residual(b, a)
    ratio = change/abs(loaded)
    return dict(open=opened, loaded=loaded, change=ratio, field_error=error,
                flux_pass=abs(ratio) <= .05, field_pass=error <= .15)


def masks(signals, t, west):
    # Real modal signals. Construct analytic envelopes without scipy.signal.
    freq = np.fft.fftfreq(len(t))
    gain = np.where((freq == 0) | (freq == -.5), 1, 2*(freq > 0))
    envelopes = abs(np.fft.ifft(np.fft.fft(signals)*gain))
    centre = west["centre_um_c"]
    for (h, d), packet in zip(WINDOWS, west["packets"], strict=True):
        for i, env in zip((0, 2), envelopes, strict=True):
            pulse = arm.bend.packet(t, env, centre, h, d)
            expected = packet["pulses"][i]
            close(pulse["edge_ratio"], expected["edge_ratio"])
            close(pulse["peak_offset_um_c"], expected["peak_offset_um_c"])
            eligible = pulse["isolated"] and (i == 2 or min(west["guard_um_c"][0]) > h+d)
            require(eligible == packet["eligible"][i], "Eligibility changed")
        mask = abs(t-centre-d) <= h
        x, y = signals[:, mask]
        close(np.linalg.norm(x-y)/np.linalg.norm(y), packet["trace"][0])


def matched(west, j, narrow, triplets, dual, m):
    w, k = divmod(j, len(WINDOWS))
    prior = west["bands"][w][k]
    packet = west["packets"][k]
    expected = prior["comparisons"][0]
    control = arm.triplet(triplets[0], dual, 1/m, 1)
    modes = [dual@v[1].ravel() for v in triplets]
    check = arm.original.against_loaded(triplets[0], triplets[1][1], *modes, packet["trace"][0], 1/m, 1)
    close([narrow["open"], narrow["loaded"], abs(narrow["change"]), narrow["field_error"]],
          [prior["controls"][0]["net"], expected["net"], expected["flux_error"], expected["field_error"]])
    eligible = packet["eligible"][0] and packet["eligible"][2]
    joint = control["passed"] and check["numerical_pass"] if eligible else None
    require(control["passed"] == prior["controls"][0]["passed"]
            and check["numerical_pass"] == expected["numerical_pass"]
            and joint is expected["joint_pass"], "Arm decision mismatch")
    return eligible, joint


def summary(rows):
    def passes(r, k):
        return r[k]["flux_pass"] and r[k]["field_pass"]
    kept = [r for r in rows if r["eligible"]]
    misses = [r for r in kept if not passes(r, "narrow")]
    repaired = sum(passes(r, "wide") for r in misses)
    return dict(eligible=len(kept), original_pass=sum(r["joint_pass"] for r in kept),
                narrow_pass=len(kept)-len(misses), wide_pass=sum(passes(r, "wide") for r in kept),
                repaired=repaired, widening_sufficient=bool(misses) and repaired == len(misses))


def review(data, record):
    m = record["mesh"]
    parent = box.arm.ROOT/f"datasets/ring-matched-r{m}"
    _, _, launch, _, main = box.arm.bend.prepare(parent, m, "loaded")
    grid = box.receivers(main, "loaded")
    identity = box.provenance(parent)
    west, = [p for p in record["passages"] if p["angle"] == 180]
    stages, boxes, original, signals = [], [], [], []
    for role in box.ROLES:
        saved, = [r for r in record["stages"] if r["role"] == role]
        info, raw, cuts, triplet = capture(data, saved, grid, launch, identity)
        stages.append(info)
        if role == "straight":
            t = raw["time_um_c"]
            u, v = [slice(*s) for s in grid["crop"]]
            dual = fit.weights(fit.basis(raw), 1/m)
            incident = [fit.incident(raw, wave) for wave in fit.WAVES]
            weights = np.array([fit.window(t, west["centre_um_c"]+d, h, wave)/inc
                                for wave, inc in zip(fit.WAVES, incident, strict=True) for h, d in WINDOWS])
            ref, baseline = transform(weights, cuts), triplet
        else:
            triplet -= baseline
            signals.append(triplet[:, 1].reshape(len(t), -1)@dual[1])
            # Independently transform original traces after subtraction.
            old = np.tensordot(weights, triplet, axes=1)
            new = transform(weights, cuts)-ref
            close(old[:, 1], new[:, 6, :, u, v])
            boxes.append(new)
            original.append(old)
        del cuts, triplet
    masks(np.array(signals), t, west)
    rows = []
    for j, (a, b) in enumerate(zip(*boxes, strict=True)):
        narrow = aperture(a[6, :, u, v], b[6, :, u, v], m)
        eligible, joint = matched(west, j, narrow, [s[j] for s in original], dual, m)
        opened, loaded, change = powers(a[:6], b[:6], m)
        rows.append(dict(eligible=eligible, joint_pass=joint, narrow=narrow, wide=aperture(a[6], b[6], m),
                         face_open=opened.tolist(), face_loaded=loaded.tolist(), face_change=change.tolist(),
                         outward_change=float(change.sum())))
    return dict(mesh=m, stages=stages, crop=grid["crop"].tolist(), launch_sha256=sha(launch),
                centre_um_c=west["centre_um_c"], incident_ri=[[float(a.real), float(a.imag)] for a in incident],
                fixed_index=len(WINDOWS)+WINDOWS.index((17, 0)), rows=fit.public_view(rows), summary=summary(rows))


def report(data):
    path = data.with_name("ring-arm")/"full.json.gz"
    digest = json.loads(gzip.decompress(box.RULE.with_name("ring-arm.json.gz").read_bytes()))["full_sha256"]
    require(sha(path) == digest, "Unregistered arm data")
    prior = json.loads(gzip.decompress(path.read_bytes()))
    require(prior["windows"] == list(map(list, WINDOWS)) and prior["wave_um"] == list(fit.WAVES)
            and prior["reducer_sha256"] == sha(arm.__file__) and prior["timing_sha256"] == sha(fit.TIMES)
            and [r["mesh"] for r in prior["records"]] == [24, 28], "Unmatched parent")
    records = [review(data, r) for r in prior["records"]]
    ids = {stage["acquisition_id"] for r in records for stage in r["stages"]}
    old_ids = {s["performance"]["acquisition_id"] for r in prior["records"] for s in r["stages"]}
    require(len(ids) == 6 and ids.isdisjoint(old_ids), "Reused acquisition")
    return dict(protocol_sha256=sha(box.RULE), reducer_sha256=sha(__file__), arm_sha256=digest,
                wave_um=fit.WAVES, windows=WINDOWS, faces=FACES, records=records,
                order="Wavelength then window. Fixed index at second wavelength, (17,0).",
                convention="Straight-subtracted, incident-normalized. Centre -y change=(loaded-open)/abs(loaded). "
                           "Faces outward signed loaded-open. Finite windows cannot establish dissipation. "
                           "Joint pass inherited. Aperture tests only use flux and E/H residual. "
                           "Rows rounded to 8 significant digits after all decisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = report(args.data)
    for record in result["records"]:
        print(record["mesh"], record["summary"])
    encoded = arm.original.encode(result)
    if args.output.exists():
        require(encoded == args.output.read_bytes(), "Existing reduction differs")
    else:
        with args.output.open("xb") as fp:
            fp.write(encoded)
