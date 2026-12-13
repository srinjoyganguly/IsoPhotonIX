"""Check measured E/H identity first, then compare binary-guide loss and target sensitivity."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

K0 = 2*np.pi/1.55


def balanced(a, b):
    """Independent trapezoidal cross-check without flattening or phase alignment."""
    def integrate(v):
        return np.trapezoid(np.trapezoid(v, axis=-1), axis=-1).sum()

    def inner(x, y):
        power = integrate(abs(x)**2)*integrate(abs(y)**2)
        if not np.isfinite(power) or power <= 0:
            raise ValueError("Invalid E/H aperture.")
        return integrate(x.conj()*y)/np.sqrt(power)

    return float(abs(inner(a[:2], b[:2]) + inner(a[2:], b[2:]))/2)


def power_loss(indices):
    return float(2*K0*(indices[1].imag - indices[0].imag))


def identity(scores):
    return bool(len(scores) and np.all(np.isfinite(scores)) and min(scores) >= .95)


def difference(first, second, eligible, limit):
    if not eligible or second == 0:
        return dict(relative=None, passed=None)
    if not np.isfinite([first, second]).all():
        raise ValueError("Nonfinite response.")
    error = float(abs(first / second - 1))
    return dict(relative=error, passed=bool(first > 0 and second > 0 and error <= limit))


def contrast(a, b, eligible, limit):
    """Both extinction states must pass. The denominator is the second arm."""
    return dict(identity=eligible,
                index=[difference(i.real, j.real, eligible, .005) for i, j in zip(a, b, strict=True)],
                loss=difference(power_loss(a), power_loss(b), eligible, limit))


def perturbation(low, high, nominal, eligible):
    derivative = (high.real-low.real)/.002
    predicted = float(2*K0*.001*derivative)
    return dict(predicted_per_um=predicted if eligible else None,
                comparison=difference(predicted, power_loss(nominal), eligible, .05))


def original_bounds(step, basis):
    import check_lossy_mode_cluster as cluster
    import measure_lossy_target as capture

    original = capture.pinned_data()["vector-lossy-cluster.json"]
    if capture.sha(Path(cluster.__file__)) != original["analysis_source_sha256"]:
        raise ValueError("Original subspace analysis changed.")
    result = cluster.measure(step/"tracked-lossy-tidy", basis)
    bounds = []
    for case, row in zip(original["cases"], result["cases"], strict=True):
        keys = ("resolution", "extinction", "offset_cells", "original_fields_sha256",
                "native_fields_sha256", "rotation_excluded", "full_rank_checks_pass")
        bound = row["relaxed_EH_upper_bound"]
        if (any(case[key] != row[key] for key in keys)
                or abs(case["relaxed_EH_upper_bound"]-bound) > 1e-12):
            raise ValueError("Four-candidate subspace test did not reproduce.")
        if row["resolution"] == 80:
            bounds.append(dict(k=row["extinction"], bound=bound, excluded=row["rotation_excluded"],
                               sha256=row["original_fields_sha256"], loss_per_um=None))
    return bounds


def native_dissipation(folder, res, pair, eligible):
    """Secondary check using measured native dielectric tensors and all three E components."""
    from check_open_lossy_tidy import sha
    fields = []
    for k, (_, _, digest) in zip((0., .001), pair, strict=True):
        path = folder/f"r{res}-w3.0-p0.4-k{k}"/"fields.npz"
        if sha(path) != digest:
            raise ValueError("Wrong native field source.")
        with np.load(path, allow_pickle=False) as archive:
            fields.append((archive["E"][0], archive["H"][0], archive["eps"]))
    e, h, eps = fields[0]
    twice_power = np.real(e[1]*h[2].conj() - e[2]*h[1].conj()).sum()/res**2
    if abs(twice_power-2) > 1e-10 or np.any(eps.imag):
        raise ValueError("Native lossless field normalization failed.")
    # The native Maxwell equations use vacuum-impedance-scaled H.
    estimate = K0*np.sum(fields[1][2].imag*abs(e)**2)/res**2/twice_power
    values = [m[0] for m in pair]
    return dict(secondary_estimate_per_um=float(estimate) if eligible else None,
                vs_increment=difference(estimate, power_loss(values), eligible, .05))


def review(root, step, basis):
    import measure_lossy_target as capture
    from check_open_lossy_tidy import overlap, sha

    refs, old = capture.controls(step, basis)
    protocol = json.loads(capture.PROTOCOL.read_bytes())["r80"]
    raw = {}
    job_ids = set()
    for stage in capture.stages():
        arm = capture.restore(root, stage)
        row = arm[2]
        start = json.loads((capture.stage_dir(root, stage)/"start.json").read_bytes())
        if (start != {key: row[key] for key in ("job_id", "config", "device")}
                or row["job_id"] in job_ids or row["device"] != "local CPU"
                or not 0 < row["solver_wall_s"] <= row["stage_wall_s"]
                or row["process_peak_rss_KiB"] <= 0):
            raise ValueError("Inconsistent stage checkpoint.")
        job_ids.add(row["job_id"])
        raw[80, *stage] = arm
    raw.update({(res, 3., 1.8, k, 0.): arm for (res, k), arm in old.items()})
    checked = []

    def score(a, b):
        value = overlap(a, b)
        err = abs(balanced(a, b)-value)
        if not np.isfinite(err) or err > 1e-12:
            raise ValueError("Independent E/H quadrature mismatch.")
        checked.append(err)
        return value

    measurements = []
    for (res, span, target, k, delta), (idx, field, row) in raw.items():
        tracker = score(field, refs[40, k][1])
        matched = score(field, refs[res, k][1])
        replay = "job_id" not in row
        audit = {key: value for key, value in row.items() if key != "config"}
        measurements.append(dict(res=res, span_um=span, target=target, k=k, delta_real_core=delta,
                                 replay=replay, tracker_overlap=tracker, matched_overlap=matched,
                                 signed_imaginary_index=idx.imag, **audit))

    native = []
    for res, folder in ((40, basis), (80, step/"fine-shared-tensor/native")):
        pair = [refs[res, k] for k in capture.K]
        values = [m[0] for m in pair]
        scores = [score(pair[0][1], pair[1][1])]
        scores.extend(score(refs[40, k][1], refs[res, k][1]) for k in capture.K)
        valid = identity(scores)
        native.append(dict(res=res, fields_sha256=[m[2] for m in pair],
                           n_eff=[[n.real, n.imag] for n in values], overlap_min=min(scores),
                           signed_leakage_per_um=2*K0*values[0].imag,
                           increment_per_um=power_loss(values) if valid else None,
                           **native_dissipation(folder, res, pair, valid)))

    def matched(res, fields):
        return [score(field, refs[rr, k][1])
                for k, field in zip(capture.K, fields, strict=True) for rr in (40, res)]

    pairs, response, comparisons = {}, [], []
    for res, span, target in [(40, 3., 1.8)] + [
        (80, w, t) for w in protocol["span_um"] for t in protocol["target_neff"]
    ]:
        sample = [raw[res, span, target, k, 0.] for k in capture.K]
        values, fields = [s[0] for s in sample], [s[1] for s in sample]
        scores = matched(res, fields) + [score(*fields)]
        valid = identity(scores)
        pairs[res, span, target] = values, fields, valid
        row = dict(res=res, span_um=span, target=target, overlap_min=min(scores),
                   pair_overlap=scores[-1], identity=valid, signed_leakage_per_um=2*K0*values[0].imag,
                   increment_per_um=power_loss(values) if valid else None,
                   vs_native=contrast([refs[res, k][0] for k in capture.K], values, valid, .05))
        if res == 80 and target == 1.8:
            perturbed = [raw[res, span, target, 0., change]
                         for change in protocol["delta_real_core_for_derivative"]]
            matches = [score(f, reference) for _, f, _ in perturbed
                       for reference in (fields[0], refs[40, 0.][1], refs[80, 0.][1])]
            matches.append(score(perturbed[0][1], perturbed[1][1]))
            row["derivative"] = dict(min_overlap=min(matches), **perturbation(
                perturbed[0][0], perturbed[1][0], values, valid and identity(matches)))
        response.append(row)

    def compare(label, first, second):
        a, fa, ok_a = pairs[first]
        b, fb, ok_b = pairs[second]
        scores = [score(x, y) for x, y in zip(fa, fb, strict=True)]
        comparisons.append(dict(factor=label, first=first, second=second, overlaps=scores,
                                **contrast(a, b, ok_a and ok_b and identity(scores), .03)))

    compare("resolution", (40, 3., 1.8), (80, 3., 1.8))
    for target in protocol["target_neff"]:
        compare("span_um", (80, 3., target), (80, 5., target))
        if target != 1.8:
            for span in protocol["span_um"]:
                compare("target", (80, span, target), (80, span, 1.8))

    return dict(protocol_sha256=sha(capture.PROTOCOL), reduction_sha256=sha(Path(__file__)),
                acquisition={key: value for key, value in raw[80, 5., 1.8, 0., 0.][2]["config"].items()
                             if key not in ("target", "span_um", "k", "delta_core")},
                comparison_tuple=["cells_per_um", "span_um", "target_neff"],
                observations=measurements, native=native, responses=response, contrasts=comparisons,
                max_overlap_disagreement=max(checked), rejected_four_mode=original_bounds(step, basis))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "step", "basis", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    data = review(args.root, args.step, args.basis)
    with args.output.open("xb") as output:
        output.write(gzip.compress((json.dumps(data, separators=(",", ":"), allow_nan=False)+"\n").encode(),
                                   mtime=0))
    for row in data["responses"]:
        print(row["res"], row["span_um"], row["target"], row["overlap_min"],
              row["signed_leakage_per_um"], row["increment_per_um"])
