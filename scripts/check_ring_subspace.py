"""Resolve a signed change of flux into straight-mode and complementary terms."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import check_ring_direction as direction
from scripts.reduce_ring_arm import fit, run, sha, stage, original, WINDOWS

RULE = run.PROTOCOL.with_name("ring-subspace-protocol.json")
PAIRS = ((0, 2), (1, 2), (1, 0))


def equal(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=False)


def decompose(fields, basis, dual, dx):
    """The projections are orthogonal for signed flux, not separately for |E|² or |H|²."""
    amplitudes = fields.reshape(len(fields), -1) @ dual.T
    part = np.tensordot(amplitudes, basis, axes=1)
    rest = fields - part
    equal(rest.reshape(len(fields), -1) @ dual.T, 0.)
    direct, projected, remainder = [fit.flux(f, dx) for f in (fields, part, rest)]
    equal(projected, abs(amplitudes[:, 0])**2 - abs(amplitudes[:, 1])**2)
    equal(direct, projected + remainder)
    return np.stack([direct, projected, remainder], axis=1)


def known_wave():
    # Orthogonal polarisation has E_z, H_u. Equal signs give negative power.
    mode = np.array([1., 0., 0., 2.])[:, None, None]
    basis, dual = direction.pair(mode, 1.)
    wave = (1+2j)*basis[0] - 3j*basis[1] + np.array([0., 2j, 1j, 0.])[:, None, None]
    result = decompose(wave[None], basis, dual, 1.)
    equal(result, [[-5., -4., -1.]])
    return result[0].tolist()


def check(folder, record):
    m = record["mesh"]
    raw = {}
    for saved in record["stages"]:
        role = saved["role"]
        receipt, fields = stage(folder, m, role)
        if saved != receipt:
            raise ValueError("Changed arm stage")
        raw[role] = fields
    basis, dual = direction.pair(fit.basis(raw["straight"]), 1/m)
    t = raw["straight"]["time_um_c"]
    for i, cut in enumerate(record["passages"]):
        for wave, band in zip(fit.WAVES, cut["bands"], strict=True):
            w = np.stack([fit.window(t, cut["centre_um_c"]+d, h, wave) for h, d in WINDOWS])
            values = []
            for role in ("open", "long-open", "loaded"):
                ref = raw["long-straight" if role=="long-open" else "straight"]
                data = raw[role]["cuts"][:, 3*i+1].astype(float) - ref["cuts"][:, 3*i+1]
                spectra = (w/fit.incident(ref, wave)) @ data.reshape(len(t), -1)
                values.append(decompose(spectra.reshape(len(w), *data.shape[1:]), basis, dual, 1/m))
            for j, (window, case) in enumerate(zip(WINDOWS, band, strict=True)):
                # Independent power difference using the stored native projections.
                tests = case["comparisons"]
                loaded = np.asarray(tests[0]["modal_ri"])
                equal(loaded, tests[1]["modal_ri"])
                saved = [[r["net"], r["modal"]] for r in case["controls"]]
                saved.append([tests[0]["net"], sum(loaded[0]**2)-sum(loaded[1]**2)])
                for (a, b), test in zip(PAIRS, tests, strict=True):
                    first, last = values[a][j], values[b][j]
                    equal(first[:2], saved[a])
                    equal(last[:2], saved[b])
                    delta = last - first
                    independent = np.subtract(saved[b], saved[a])
                    equal(delta[2], independent[0]-independent[1])
                    if not abs(last[0]) > 0:
                        raise ValueError("Undefined flux reference")
                    yield dict(mesh=m, angle=cut["angle"], wave=wave, window=window, pair=[a,b],
                               original=test["joint_pass"], predictor=first.tolist(), target=last.tolist(),
                               change=delta.tolist(), relative=(delta/abs(last[0])).tolist())


def summary(rows):
    for m in (24, 28):
        for angle in (0, 180, 202.5):
            for a, b in PAIRS:
                selected = [r for r in rows if (r["mesh"], r["angle"], r["pair"]) == (m, angle, [a,b])]
                eligible = [r["relative"] for r in selected if r["original"] is not None]
                if len(selected)!=36 or selected[22]["window"]!=(17,0) or selected[22]["wave"]!=fit.WAVES[1]:
                    raise ValueError("Changed windows")
                yield dict(example=selected[22], eligible=len(eligible),
                           larger=sum(abs(r)>abs(p) for _,p,r in eligible),
                           bounds=[[min(v),max(v)] for v in zip(*eligible)],
                           status="".join({None:"-",False:"F",True:"P"}[r["original"]] for r in selected))


def review(folder):
    control = known_wave()
    rule = json.loads(RULE.read_bytes())
    parent = folder/"full.json.gz"
    if (sha(parent)!=rule["arm_full"] or sha(direction.__file__)!=rule["directions"]
            or sha(fit.__file__)!=rule["basis"]):
        raise ValueError("Changed arm evidence or projections")
    data = json.loads(gzip.decompress(parent.read_bytes()))
    if (sha(direction.arm.__file__)!=data["reducer_sha256"] or sha(run.PROTOCOL)!=data["protocol_sha256"]
            or [r["mesh"] for r in data["records"]]!=[24,28]):
        raise ValueError("Changed parent study")
    rows = [row for record in data["records"] for row in check(folder, record)]
    report = list(summary(rows))
    full = folder/"subspace.json.gz"
    blob = original.encode(rows)
    if not full.exists():
        with full.open("xb") as stream:
            stream.write(blob)
    if full.read_bytes()!=blob:
        raise ValueError("Changed full signed flux replay")
    return dict(protocol_sha256=sha(RULE), script_sha256=sha(Path(__file__)), full_sha256=sha(full),
                columns=["signed total", "projected", "complement"], changes="target minus predictor",
                roles=["open", "long-open", "loaded"], known=control, comparisons=len(rows),
                status="Wave then window. P pass, F fail, - ineligible. All refer to the original arm test.",
                relative="Divided by absolute signed target total", summary=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = review(args.data)
    with args.output.open("xb") as stream:
        stream.write(original.encode(result))
