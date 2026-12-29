"""Score every registered mode pair, mesh and origin without selecting an offset."""
import argparse
import gzip
import json
from itertools import combinations
from pathlib import Path

import numpy as np

if __package__:
    from . import measure_lossy_origin as design
    from . import reduce_lossy_target as metrics
else:
    import measure_lossy_origin as design
    import reduce_lossy_target as metrics


def fraction(edge, face, middle):
    """Independent integral from the cumulative width inside a slab."""
    dual = edge if middle else np.r_[edge[0] - np.diff(edge)[-1]/2, edge[:-1] + np.diff(edge)/2]
    width = np.diff(dual)
    return np.diff(np.clip(dual, -face, face))/width, width


def tensor_check(path, stage, row):
    from check_open_lossy_tidy import CORE, CLAD
    core, bg = complex(CORE+stage.delta, stage.k)**2, CLAD**2
    error = 0.
    with np.load(path, allow_pickle=False) as file:
        for key in ("Ex", "Ey", "Ez"):
            fy, dy = fraction(file["y_boundaries"], .25, key == "Ey")
            fz, dz = fraction(file["z_boundaries"], .11, key == "Ez")
            total = float((dy@fy)*(dz@fz))
            if abs(total-.11) > 1e-12:
                raise ValueError("Incorrect silicon fraction integral.")
            eps = file[key]
            if stage.arm == "binary":
                mask = abs(eps-core) < abs(eps-bg)
                expected = np.where(mask, core, bg)
                if not stage.replay and abs(dy@mask@dz-row["areas_um2"][key]["binary"]) > 1e-12:
                    raise ValueError("Unexpected binary silicon area.")
            else:
                # Equivalent laminate susceptibility in the normal direction.
                scale = 1.
                if key != "Ex":
                    normal = fy[:, None] if key == "Ey" else fz[None, :]
                    scale = bg/(core-normal*(core-bg))
                expected = bg + np.outer(fy, fz)*(core-bg)*scale
            if eps.shape != expected.shape or not np.allclose(eps, expected, rtol=0, atol=2e-5):
                raise ValueError("Archived constitutive components disagree.")
            error = max(error, float(abs(expected-eps).max()))
    return error


def evaluate(raw, refs, old, score, study=design):
    pairs, cases, mesh, shifts, truncation, slopes = {}, [], [], [], [], []
    for stage in study.stages():
        if stage.k or stage.delta:
            continue
        res, origin, arm, _, span, _ = stage
        pair = [raw[stage._replace(k=k)] for k in design.K]
        values, fields = [p[0] for p in pair], [p[1] for p in pair]
        matches = [[score(field, ref[r, k][1]) for ref, r in ((refs, 40), (refs, res), (old, res))]
                   for k, field in zip(design.K, fields, strict=True)]
        overlap = score(*fields)
        checks = [*np.ravel(matches), overlap]
        eligible = metrics.identity(checks)
        leak = float(2*metrics.K0*values[0].imag)
        native = metrics.contrast([refs[res, k][0] for k in design.K], values, eligible, .05)
        cases.append(dict(arm=arm, res=res, origin=origin, span_um=span, identity=eligible,
                          min_overlap=float(min(checks)), overlaps=matches, pair_overlap=overlap,
                          signed_leakage_per_um=leak, increment_per_um=metrics.power_loss(values) if eligible else None,
                          vs_native=native))
        pairs[res, origin, arm, span] = values, fields, eligible
        if study is design and (origin, arm, span) == (design.HALF, "fractional", 3.):
            shifted = [raw[stage._replace(delta=d)] for d in (-.001, .001)]
            scores = [score(f, ref) for _, f, _ in shifted for ref in
                      (fields[0], refs[40, 0.][1], refs[res, 0.][1], old[res, 0.][1])]
            scores.append(score(shifted[0][1], shifted[1][1]))
            valid = eligible and metrics.identity(scores)
            slopes.append(dict(res=res, min_overlap=min(scores), overlaps=scores, identity=valid, **metrics.perturbation(
                shifted[0][0], shifted[1][0], values, valid)))

    def compare(a, b):
        x, fx, ox = pairs[a]
        y, fy, oy = pairs[b]
        scores = [score(u, v) for u, v in zip(fx, fy, strict=True)]
        return dict(overlaps=scores, **metrics.contrast(x, y, ox and oy and metrics.identity(scores), .03))

    for arm in study.ARMS:
        for origin in study.ORIGINS:
            mesh.append(dict(arm=arm, origin=origin,
                             **compare((40, origin, arm, 3.), (80, origin, arm, 3.))))
        for res in (40, 80):
            for a, b in combinations(study.ORIGINS, 2):
                shifts.append(dict(arm=arm, res=res, first=a, second=b,
                                   **compare((res, a, arm, 3.), (res, b, arm, 3.))))
    widened = (design.ZERO, design.HALF) if study is design else ()
    for res in (40, 80):
        for origin in widened:
            a, b = [(res, origin, "fractional", span) for span in (3., 5.)]
            result = compare(a, b)
            smaller = bool(abs(pairs[b][0][0].imag) < abs(pairs[a][0][0].imag))
            truncation.append(dict(res=res, origin=origin, **result,
                                   background_decreased=smaller if result["identity"] else None))
    return dict(overlap_order=["native40", "native_same_resolution", "original_binary"],
                cases=cases, mesh=mesh, origins=shifts, truncation=truncation, derivative=slopes)


def review(root, step, basis, previous, study=design):
    from check_open_lossy_tidy import sha, overlap
    refs, old, raw = study.controls(step, basis, previous)
    audit, tensor, checked = [], [], []
    for s in study.stages():
        replay = s in raw
        if replay:
            folder = previous/f"{s.arm}-r{s.res}-k{s.k}"
        else:
            folder = root/s.name
            raw[s] = study.restore(root, s)
        row = raw[s][2]
        tensor.append(tensor_check(folder/"fields.npz", s, row))
        audit.append(dict(stage=s, replay=replay, **{k: v for k, v in row.items() if k != "config"}))
    if len({r["job_id"] for r in audit}) != len(audit):
        raise ValueError("A job was counted twice.")

    def score(a, b):
        value = metrics.balanced(a, b)
        error = abs(value-overlap(a, b))
        if not np.isfinite(error) or error > 1e-12:
            raise ValueError("E/H quadrature discrepancy.")
        checked.append(error)
        return value

    comparisons = evaluate(raw, refs, old, score, study)
    if study is not design:
        for case in comparisons["cases"]:
            case["held_out"] = case["origin"] in study.HELD
    config = study.config(next(study.stages()))
    del config["stage"]
    return dict(schema=json.loads(study.RULE.read_bytes())["schema"], protocol_sha256=sha(study.RULE),
                acquisition=config, reduction_sha256=sha(Path(__file__)),
                stage_order=list(design.Stage._fields), observations=audit, **comparisons,
                max_tensor_disagreement=max(tensor), max_overlap_disagreement=max(checked),
                overlap_checks=len(checked))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "step", "basis", "previous", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--vertical", action="store_true")
    args = parser.parse_args()
    import measure_lossy_vertical as vertical
    report = review(args.root, args.step, args.basis, args.previous, vertical if args.vertical else design)
    with args.output.open("xb") as out:
        out.write(gzip.compress((json.dumps(report, separators=(",", ":"), allow_nan=False)+"\n").encode(), mtime=0))
    for r in report["cases"]:
        print(r["arm"], r["res"], *r["origin"], r["span_um"], r["min_overlap"],
              r["signed_leakage_per_um"], r["increment_per_um"])
