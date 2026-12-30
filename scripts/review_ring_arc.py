"""Test arc continuation against an unchanged lower bus in fixed west planes."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts import measure_ring_arc as run, review_ring_seam as seam

old, require, sha = seam.old, seam.require, seam.sha
PARENT = run.PLAN.with_name("ring-seam.json.gz")
PAIRS = ("O/S", "C1/S", "C2/S", "C1/C2")


def read_cuts(saved, index, t):
    values = saved["cuts"]
    require(values.shape == (len(t), len(saved["xyz_grid"]), 4, *saved["xyz_grid"].shape[1:3])
            and values.dtype == np.float32 and np.all(np.isfinite(values))
            and np.any(values, axis=(0, 2, 3, 4)).all(), "Missing field traces")
    return values[:, index]


def capture(folder, case, pins):
    m = case["mesh"]
    cuts, refs, stages, previous = {}, {}, [], {}
    for role, pin in zip(run.seam.ROLES, pins, strict=True):
        path = folder.with_name("ring-seam")/f"r{m}-{role}.json"
        raw = path.with_suffix(".npz")
        require(pin["role"] == role and sha(path) == pin["receipt_sha256"]
                and sha(raw) == pin["fields_sha256"], "Changed parent field archive")
        previous[role] = json.loads(path.read_bytes()), raw
        with np.load(raw) as data:
            t = data["time_um_c"]
            if role == "straight":
                refs[role] = dict(time_um_c=t, projections=data["projections"])
                np.testing.assert_array_equal(data["crop"], case["crop"])
            np.testing.assert_array_equal(t, refs["straight"]["time_um_c"])
            cuts[role] = read_cuts(data, list(run.CUTS), t)
    for role in run.ROLES:
        straight = role.endswith("straight")
        prev, raw = previous["straight" if straight else "lower-only"]
        rec = run.bind(run.arm.validate)(folder, m, role)
        shape = rec["geometry"]["shape"]
        n = shape[1]
        require(all(rec[k] == prev[k] for k in ("source", "launch_sha256", "versions")),
                "Changed launch or runtime")
        if not straight:
            require(rec["operator"]["source_links"] == prev["operator"]["links_sha256"]
                    and rec["operator"]["parent"] == prev["operator"]["intervention"]["original"],
                    "Changed reciprocal operator")
        path = folder/f"r{m}-{role}.json"
        control = dict(prev, performance=dict(prev["performance"], grid_shape=shape, cells=math.prod(shape)))
        stage = old.box.telemetry(path, rec, control)
        with np.load(path.with_suffix(".npz")) as now, np.load(raw) as before:
            for k in ("time_um_c", "crop", "basis_E_0", "basis_H_0", "basis_E_1", "basis_H_1",
                      "mode_neff", "mode_edge_fraction", *rec["source"]):
                np.testing.assert_array_equal(now[k], before[k])
            for k in ("axes", "xyz_grid"):
                np.testing.assert_array_equal(now[k], before[k][list(run.CUTS)])
            links = "reciprocal_links_midplane"
            require((links in now) == (links in before) == (not straight), "Wrong link set")
            for k in ("permittivity_midplane", "inverse_xy_midplane", *((links,) if not straight else ())):
                np.testing.assert_array_equal(now[k], before[k][..., :n])
            np.testing.assert_array_equal(now["permittivity_cross_section"],
                                          before["permittivity_cross_section"][:, :n])
            if straight:
                refs[role] = dict(time_um_c=t, projections=now["projections"])
            cuts[role] = read_cuts(now, slice(None), t)
        stages.append(dict(stage, shape=shape, mesh=m))
    return cuts, refs, stages


def kernels(t, case):
    keys = [(w, h, d) for w in old.fit.WAVES for h, d in old.windows]
    dt = t[1]-t[0]
    require(dt > 0 and np.all(np.diff(t) > 0), "Invalid sample times")
    phase = np.stack([old.fit.window(t, case["centre_um_c"]+d, h, w) for w, h, d in keys])
    # A second construction forms the two real quadratures by support, without clipping.
    separate = []
    for w, h, d in keys:
        u = abs(t - (case["centre_um_c"]+d))/h
        gate = np.zeros_like(u)
        gate[u <= .65] = 1
        edge = (u > .65) & (u < 1.)
        gate[edge] = np.sin(np.pi*(1-u[edge])/.7)**2
        arg = 2*np.pi*t/w
        separate.append(gate*dt*(np.cos(arg)+1j*np.sin(arg)))
    np.testing.assert_allclose(phase, separate, rtol=1e-11, atol=1e-15)
    return phase, abs(phase[:18])**2/dt


def transform(raw, kernel, scale):
    flat = raw.reshape(len(raw), -1)
    out = (kernel.real@flat+1j*(kernel.imag@flat))/scale[:, None]
    # Direct DFT on the aperture integral of each field, including every time sample.
    trace = raw.sum(axis=(2, 3))
    check = np.array([np.sum(k[:, None]*trace, axis=0)/s for k, s in zip(kernel, scale, strict=True)])
    fields = out.reshape(len(kernel), *raw.shape[1:])
    np.testing.assert_allclose(fields.sum(axis=(2, 3)), check, rtol=1e-9, atol=1e-11)
    return fields


def reduce(cuts, refs, case):
    t = refs["straight"]["time_um_c"]
    kernel, pulse = kernels(t, case)
    inc = {k: [old.fit.incident(r, w) for w in old.fit.WAVES] for k, r in refs.items()}
    seam.close(inc["straight"], [complex(*v) for v in case["incident_ri"]])
    for row in inc.values():
        require(np.isfinite(row).all() and min(map(abs, row)) > 0, "Invalid incident normalization")
    def at(i, u, z):
        raw, spectrum = {}, {}
        for label, device, ref in (("O", "open", "straight"), ("S", "lower-only", "straight"),
                                   ("C1", "near-arc", "near-straight"), ("C2", "far-arc", "far-straight")):
            x = cuts[device][:, i, :, u, z].astype(float)-cuts[ref][:, i, :, u, z]
            raw[label] = x
            spectrum[label] = transform(x, kernel, np.repeat(inc[ref], len(old.windows)))
        def result(pair):
            a, b = pair.split("/")
            return np.vstack([seam.measures(f[a], f[b], case["mesh"], weights)
                              for f, weights in ((spectrum, None), (raw, pulse))])
        return np.stack([result(p) for p in PAIRS])
    narrow = [slice(*c) for c in case["crop"]]
    values = np.array([[at(i, *narrow), at(i, slice(None), slice(None))] for i in range(3)])
    return values.transpose(2, 0, 1, 3, 4), {k: [[v.real, v.imag] for v in a] for k, a in inc.items()}


def decisions(values, eligible):
    require(values.shape == (4, 3, 2, 54, 4) and eligible.shape == (54,), "Missing comparisons")
    scores = values[..., :2]
    finite = np.isfinite(values).all(axis=-1) & (values[..., 3] != 0)
    passed = finite & (abs(scores) <= [.05, .15]).all(axis=-1)
    def count(mask):
        return dict(n=int(mask.sum()), joint=passed[..., mask].sum(-1).tolist(),
                    missing=(~finite[..., mask]).sum(-1).tolist(),
                    all_three=passed[1:, :, :, mask].all(axis=0).sum(-1).tolist())
    return [count(eligible & (np.arange(54) < 36)), count(eligible & (np.arange(54) >= 36))]


def report(folder):
    parent = old.load(PARENT)
    prior = folder.with_name("ring-seam")/"full.json.gz"
    require(sha(PARENT) == json.loads(run.PLAN.read_bytes())["parent"] and sha(prior) == parent["full"]
            and sha(seam.__file__) == parent["script"] and sha(seam.run.__file__) == parent["worker"]
            and sha(seam.run.PLAN) == parent["protocol"], "Changed seven-plane control")
    controls = old.load(old.box.OUTPUT)["records"]
    full, records, stages = [], [], []
    ids = {s["acquisition_id"] for s in parent["stages"]}
    for j, (case, row, saved) in enumerate(zip(controls, parent["records"], old.load(prior), strict=True)):
        m = case["mesh"]
        require(m == row["mesh"] == (24, 28)[j], "Unexpected mesh")
        cuts, refs, info = capture(folder, case, parent["stages"][3*j:3*j+3])
        for s in info:
            require(s["acquisition_id"] not in ids, "Repeated acquisition")
            ids.add(s["acquisition_id"])
        stages.extend(info)
        values, inc = reduce(cuts, refs, case)
        del cuts
        np.testing.assert_allclose(values[0], np.asarray(saved, float)[list(run.CUTS)],
                                   rtol=2e-6, atol=1e-13, equal_nan=True)
        status = row["status"]
        eligible = np.array(list(status+status[:18])) != "-"
        isolated = np.tile(row["isolated"], 3)
        stats = decisions(values, eligible)
        records.append(dict(mesh=m, incident_ri=inc, status=status, isolated=row["isolated"],
                            primary=stats, with_single=decisions(values, eligible & isolated)))
        print(m, [(s["n"], s["joint"], s["all_three"]) for s in stats], flush=True)
        full.append(np.where(np.isfinite(values), values, None).tolist())
    file = folder/"full.json.gz"
    old.write(file, full)
    return dict(protocol=sha(run.PLAN), script=sha(__file__), worker=sha(run.__file__),
                full=sha(file), pairs=PAIRS, stages=stages, records=records, planes_um=[-.75, 0, .75],
                windows=old.windows, wave_um=old.fit.WAVES,
                order="Mesh, spectrum then pulse. Counts by pair, y, narrow/wide. all_three excludes O/S. "
                      "Full data by mesh, pair, y, crop, window, (second-first)/abs(second), balanced "
                      "field error, first and second flux. Phase not shifted. Null undefined.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    old.write(args.output, report(args.folder))
