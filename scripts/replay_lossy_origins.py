"""Replay field-identity gates and recompute index and loss decisions from the compact receipts."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"docs"/"verification"
K0 = 2*math.pi/1.55


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok):
    if not ok:
        raise ValueError("Lossy mode receipt, registration or derived decision changed.")


def equal(value, expected):
    if expected is None:
        check(value is None)
    else:
        check(math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-15))


def delta(row, a, b, limit, valid):
    if valid and b != 0:
        error = abs(a/b-1)
        equal(row["relative"], abs(a-b)/abs(b))
        check(row["passed"] is (a > 0 and b > 0 and error <= limit))
    else:
        check(row == {"relative": None, "passed": None})


def loss(pair):
    return 2*K0*(pair[1].imag-pair[0].imag)


def eligible(scores):
    check(all(0 <= v <= 1+1e-12 for v in scores))
    return min(scores) >= .95


def compare(row, a, b, valid, limit):
    check(row["identity"] is valid)
    for result, i, j in zip(row["index"], a, b, strict=True):
        delta(result, i.real, j.real, .005, valid)
    delta(row["loss"], loss(a), loss(b), limit, valid)


def replay(data, study):
    vertical = study == "vertical"
    check(study in ("origin", "vertical"))
    protocol = BASE/f"vector-lossy-{study}-protocol.json"
    rule = json.loads(protocol.read_bytes())
    check(data["schema"] == rule["schema"])
    for name, expected in rule["pins"].items():
        check(digest(ROOT/name) == expected)
    check(data["acquisition"]["protocol"] == data["protocol_sha256"] == digest(protocol))
    check(data["acquisition"]["source"] == digest(ROOT/f"scripts/measure_lossy_{study}.py"))
    check(data["reduction_sha256"] == digest(ROOT/"scripts/reduce_lossy_origin.py"))
    target = json.loads((BASE/"vector-lossy-target-protocol.json").read_bytes())
    reference = BASE/"vector-lossy-default-refinement.json"
    check(digest(reference) == target["pins"][reference.name])
    native = {c["resolution"]: [complex(*r["native_n"]) for r in c["observations"]]
              for c in json.loads(reference.read_bytes())["cases"]}
    q = list(itertools.product((0., .25, .5), repeat=2))
    held = [(.125, .375), (.375, .125)]
    if vertical:
        q = sorted(q+held)
    arms = ("fractional",) if vertical else ("binary", "fractional")
    grids = (40, 80)
    ordinary = set(itertools.product(grids, q, arms, (3.,)))
    larger = set() if vertical else set(itertools.product(grids, (q[0], q[-1]), ("fractional",), (5.,)))
    obs, valid, pairs = {}, {}, {}
    check(data["max_overlap_disagreement"] <= 1e-12 and data["max_tensor_disagreement"] <= 2e-5)
    for m in data["observations"]:
        r, origin, arm, k, span, d = m["stage"]
        key = r, tuple(origin), arm, span
        check((key, k, d) not in obs)
        check(m["replay"] is (not vertical and key in ordinary and key[1] == (0., 0.)))
        check(m["device"] == "local CPU" and 0 < m["solver_wall_s"] <= m["stage_wall_s"])
        if not m["replay"]:
            check(0 <= m["sample_error"] <= 2e-5)
            for area in m["areas_um2"].values():
                check(abs((area if vertical else area["fractional"])-.11) <= 1e-12)
        obs[key, k, d] = complex(*m["n_eff"])
    check(len({m["job_id"] for m in data["observations"]}) == len(obs) == (44 if vertical else 84))
    for c in data["cases"]:
        key = c["res"], tuple(c["origin"]), c["arm"], c["span_um"]
        check(key not in pairs)
        if vertical:
            check(c["held_out"] is (key[1] in held))
        pair = pairs[key] = [obs[key, k, 0.] for k in (0., .001)]
        scores = [c["pair_overlap"], *itertools.chain(*c["overlaps"])]
        check(len(scores) == 7)
        ok = valid[key] = eligible(scores)
        equal(c["min_overlap"], min(scores))
        check(c["identity"] is ok)
        equal(c["signed_leakage_per_um"], 2*K0*pair[0].imag)
        equal(c["increment_per_um"], loss(pair) if ok else None)
        compare(c["vs_native"], native[key[0]], pair, ok, .05)
    check(pairs.keys() == ordinary | larger)
    seen = set()

    def contrast(c, a, b):
        check((a, b) not in seen and len(c["overlaps"]) == 2)
        seen.add((a, b))
        ok = valid[a] and valid[b] and eligible(c["overlaps"])
        compare(c, pairs[a], pairs[b], ok, .03)
        return ok

    for c in data["mesh"]:
        tail = tuple(c["origin"]), c["arm"], 3.
        contrast(c, (40, *tail), (80, *tail))
    for c in data["origins"]:
        a, b = tuple(c["first"]), tuple(c["second"])
        check(a < b)
        contrast(c, (c["res"], a, c["arm"], 3.), (c["res"], b, c["arm"], 3.))
    for c in data["truncation"]:
        a = c["res"], tuple(c["origin"]), "fractional", 3.
        b = (*a[:3], 5.)
        ok = contrast(c, a, b)
        check(c["background_decreased"] is (abs(pairs[b][0].imag) < abs(pairs[a][0].imag) if ok else None))
    check(len(seen) == (121 if vertical else 166))
    check(sorted(d["res"] for d in data["derivative"]) == ([] if vertical else [40, 80]))
    for d in data["derivative"]:
        key = d["res"], (.5, .5), "fractional", 3.
        ok = valid[key] and eligible(d["overlaps"])
        check(d["identity"] is ok and len(d["overlaps"]) == 9)
        equal(d["min_overlap"], min(d["overlaps"]))
        estimate = K0*(obs[key, 0., .001]-obs[key, 0., -.001]).real
        equal(d["predicted_per_um"], estimate if ok else None)
        delta(d["comparison"], estimate, loss(pairs[key]), .05, ok)
    return len(obs), len(pairs), len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", choices=("origin", "vertical"))
    selected = parser.parse_args().study
    for name in ((selected,) if selected else ("origin", "vertical")):
        with gzip.open(BASE/f"vector-lossy-{name}.json.gz") as stream:
            stages, cases, contrasts = replay(json.load(stream), name)
        print(f"{name} verified {stages} observations, {cases} pairs, {contrasts} contrasts")
