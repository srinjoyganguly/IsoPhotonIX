"""Score native propagation, fixed forecasts and independent FEM separately."""
import argparse
import gzip
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np

from scripts import measure_rail_fem as fem, measure_rail_refinement as dispatcher
from scripts.measure_rail_refinement import ARCHIVE, PLAN, checked, digest, experiment, rail
from scripts.review_rail_offset import FEM, invert, observe


def reference(rows, archived):
    values = [archived] + [row["neff"] for row in rows]
    guided = [1.45 < row["neff"] < 3.48 and .8 <= row["quasi_te_fraction"] <= 1.
              and abs(row["core_area_um2"]-.125) <= 1e-12 for row in rows]
    spread = max(values)-min(values)
    valid = len(rows) == len(fem.CASES) and all(guided) and spread <= .0005
    return dict(rows=rows, guided_area_pass=guided, maximum_change=spread, passed=valid,
                index=values[-1] if valid else None)


def recover(rows, spec, parent):
    ks = parent["fixed"]["k_cycles_per_um"]
    gates = parent["gates"]

    def samples(cases):
        parts = [rows[c] for c in cases]
        return [s["fits_per_um"][0][1] for s in parts], all(all(s["gates"].values()) for s in parts)

    controls, indices = {}, []
    for m in spec["meshes_per_um"]:
        f, valid = samples(rail.Case(m, "uniform", 0, p, ks[1]) for p in (1, 2))
        diff = abs(f[1]-f[0])
        ok = valid and diff <= gates["one_vs_two_cell_center_frequency_per_um"]
        controls[m] = dict(repeat_delta_per_um=diff, passed=ok)
        for q in spec["offsets_cells"]:
            f, valid = samples(rail.Case(m, "original", q, 1, k) for k in ks)
            row = invert(f, ks, parent["fixed"]["wavelength_um"], gates["index_linear_vs_quadratic_max"])
            indices.append(dict(**row, mesh=m, offset_cells=q, sources_pass=valid,
                                eligible=bool(ok and valid and row["interpolation"])))
    return controls, indices


def difference(a, b):
    return None if a is None or b is None else b-a


def span(values):
    return None if None in values else max(values)-min(values)


def forecast(n, archived, spec, scale, limit):
    """Fixed r32 calibration is independent of the new FEM solves."""
    result = {}
    for m in spec["meshes_per_um"]:
        def predict(q):
            old = n[32, q]
            return None if old is None else archived+(32/m)**2*(old-archived)

        q = spec["offsets_cells"]
        observed = [n[m, u] for u in q]
        parity = [predict((m/8+u) % 1) for u in q]
        predictions = dict(parity=parity, same_offset=[predict(u) for u in q], FEM=[archived]*len(q))
        errors, rms = {}, {}
        for name, values in predictions.items():
            err = [None if a is None or b is None else scale*(a-b)
                   for a, b in zip(values, observed, strict=True)]
            errors[name] = err
            rms[name] = None if None in err else sqrt(sum(e*e for e in err)/len(err))
        def shift(values):
            delta = difference(values[0], values[2])
            return None if delta is None else float(scale*delta)

        expected, actual = shift(parity), shift(observed)
        passed = None
        if None not in rms.values():
            passed = (expected*actual > 0 and abs(expected-actual) <= limit
                      and all(abs(e) <= limit for e in errors["parity"])
                      and (m != 44 or rms["parity"] < min(rms["same_offset"], rms["FEM"])))
        result[m] = dict(predicted_shift_rad=expected, observed_shift_rad=actual, rms_rad=rms,
                         predicted_minus_observed_rad=errors, passed=passed)
    return result


def compare(n, refined, spec, scale, limit):
    """Keep the raw phase decisions separate from error-cancellation diagnostics."""
    offsets = spec["offsets_cells"]

    def score(delta):
        if delta is None:
            return dict(delta_rad=None, passed=None)
        phase = float(scale*delta)
        return dict(delta_rad=phase, passed=abs(phase) <= limit)

    raw = {}
    for m in spec["meshes_per_um"]:
        raw[f"range/{m}"] = score(span([n[m, q] for q in offsets]))
        raw[f"reflection/{m}"] = score(difference(n[m, .25], n[m, .75]))
        for q in offsets:
            raw[f"mesh/{m-4}-{m}/{q}"] = score(difference(n[m-4, q], n[m, q]))
            raw[f"FEM/{m}/{q}"] = score(difference(refined, n[m, q]))

    def estimate(a, b, q):
        if n[a, q] is None or n[b, q] is None:
            return None
        return (b*b*n[b, q]-a*a*n[a, q])/(b*b-a*a)

    pairs, checks = {}, {}
    for a, b in ((36, 44), (40, 48), (40, 44)):
        key = f"{a}-{b}"
        values = [estimate(a, b, q) for q in offsets]
        pairs[key] = values
        checks[f"range/{key}"] = score(span(values))
        for q, value in zip(offsets, values, strict=True):
            checks[f"FEM/{key}/{q}"] = score(difference(refined, value))
    for i, q in enumerate(offsets):
        checks[f"pairs/{q}"] = score(difference(pairs["36-44"][i], pairs["40-48"][i]))
    return raw, dict(indices=pairs, comparisons=checks, negative_control="40-44")


def reduce(root):
    spec, parent, lanes = experiment()
    cases = [case for lane in lanes for case in lane]
    native = root/"native"
    if {p.name for p in native.iterdir()} != {c.name for c in cases}:
        raise ValueError("Incomplete or unexpected native matrix")
    rows = {}
    for case in cases:
        folder = native/case.name
        stage = checked(folder, case, spec)
        with np.load(folder/"traces.npz") as raw:
            if stage["samples"] != len(raw["time_um_c"]):
                raise ValueError("Recorded sample count differs")
            rows[case] = dict(**stage, **observe(case, raw, parent["gates"]))
    controls, indices = recover(rows, spec, parent)
    old = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    all_rows = [r for r in old["indices"] if r["domain"] == "original"] + indices
    n = {(r["mesh"], r["offset_cells"]): r["index"] if r["eligible"] else None for r in all_rows}
    archived = old["diagnostic_FEM_index"]
    if archived != json.loads(FEM.read_bytes())["independent_fem"]["fem-14-4.0"][1]:
        raise ValueError("Archived calibration conflict")
    refined = reference([fem.load(root/"fem", *c) for c in fem.CASES], archived)
    scale = 2*pi*spec["length_um"]/parent["fixed"]["wavelength_um"]
    limit = parent["gates"]["travel_phase_error_at_19um_rad"]
    raw, diagnostic = compare(n, refined["index"], spec, scale, limit)
    return dict(schema="isophotonix-rail-refinement-result-v1", protocol_sha256=digest(PLAN),
                dispatcher_sha256=digest(Path(dispatcher.__file__)),
                native={c.name: row for c, row in rows.items()}, controls=controls, indices=indices,
                offsets_cells=spec["offsets_cells"], archived_FEM=archived, refined_FEM=refined,
                forecast=forecast(n, archived, spec, scale, limit), comparisons=raw,
                limit_rad=limit, stability_pass=all(row["passed"] is True for row in raw.values()),
                cancellation_diagnostic=diagnostic, network_retested=False, continuum_qualified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = reduce(args.root)
    data = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with args.output.open("xb") as out:
        out.write(gzip.compress((data+"\n").encode(), mtime=0))
    result.pop("native")
    print(json.dumps(result, indent=2))
