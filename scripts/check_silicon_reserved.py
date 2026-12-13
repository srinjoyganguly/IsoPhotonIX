"""Blind Jellison wavelengths and cross-source checks using the installed passive fitter.

Run with the original CC0 Jellison.yml and Schinke.yml transcriptions as inputs.
No update to the packaged optical tables, fit splits or acceptance thresholds.
"""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import gzip
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from backend.geometry_draft import evaluate_material
from backend.material_fit import fit_optical_table, FitLimits

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/verification"
PROTOCOL = DOC / "silicon-reserved-protocol.json"
TRANSFER = DOC / "silicon-cross-source-protocol.json"
AMENDMENT = DOC / "silicon-reserved-input-amendment.json"
LIMITS = np.array([.01, .0005, .15])
METHODS = dict(fixed=("fixed-dictionary", "absolute"),
               refined=("continuous-variable-projection", "absolute-and-relative"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed input {path.name}.")
    return path.read_text()


def table(path, source, expected, wavelengths, paired=None):
    """Read only the pinned tabulated nk block. Cross-check the packaged wavelengths."""
    block = checked(path, expected).split("data: |")[1].split("CONDITIONS:")[0]
    rows = np.loadtxt(block.splitlines())
    nm = np.rint(rows[:, 0] * 1000).astype(int)
    if np.max(abs(nm - rows[:, 0] * 1000)) > 1e-8 or np.any(np.diff(nm) <= 0):
        raise ValueError("Nonintegral or repeated wavelength in source.")
    lookup = dict(zip(nm, rows, strict=True))
    for w, n, k in zip(source["wavelength_um"], source["n"], source["k"], strict=True):
        np.testing.assert_array_equal(lookup[round(w * 1000)], [w, n, k])
    if paired is not None:
        amendment = json.loads(AMENDMENT.read_bytes())
        data = csv.DictReader(checked(paired, amendment["sha256"]).splitlines())
        row, = [r for r in data if float(r["x"]) == 640]
        nm, _, n, k = [float(x.split("±")[0]) for x in row["printed"].split("|")]
        if 640 in lookup or nm != 640 or k != float(row["value"]):
            raise ValueError("Unexpected 640 nm transcription.")
        lookup[640] = np.array([.640, n, k])
        source = dict(source, transcription=source["transcription"] + " except 640 nm via " +
                      amendment["transcription"],
                      transcription_sha256=sha256(path.read_bytes() + paired.read_bytes()).hexdigest())
        source.pop("data_license")
    selected = np.stack([lookup[w] for w in wavelengths])
    return dict(source, **dict(zip(("wavelength_um", "n", "k"), selected.T.tolist(), strict=True)))


def readings(source):
    return {round(w * 1000): [n, k] for w, n, k in zip(
        source["wavelength_um"], source["n"], source["k"], strict=True)}


def grade(actual, estimate):
    raw, predicted = np.asarray(actual), np.asarray(estimate)
    if (raw.shape != predicted.shape or raw.ndim != 2 or not raw.size or raw.shape[1] != 2
            or not np.isfinite([raw, predicted]).all()):
        raise ValueError("Incomplete n,k predictions.")
    delta = np.abs(predicted - raw)
    if np.any(raw[:, 1] <= 1e-4):
        raise ValueError("Expected all registered extinction values above the relative floor.")
    error = np.column_stack([delta, delta[:, 1] / raw[:, 1]])
    mask = error <= LIMITS
    return dict(predicted_nk=np.asarray(estimate).tolist(), maximum=error.max(axis=0).tolist(),
                passes=mask.tolist(), joint_count=int(mask.all(axis=1).sum()))


def linear_grade(measured, waves, train, data):
    """Use exact decimal midpoints to distinguish equality from a failed limit."""
    predict = []
    for w in waves:
        i = np.searchsorted(train, w)
        if i == 0 or i == len(train) or (train[i-1] + train[i]) != 2 * w:
            raise ValueError("Expected a bracketed midpoint for the linear control.")
        predict.append([(Decimal(str(x)) + Decimal(str(y))) / 2
                        for x, y in zip(data[i-1], data[i], strict=True)])
    errors = []
    for (n, k), (pn, pk) in zip(measured, predict, strict=True):
        dn, dk = abs(pn - Decimal(str(n))), abs(pk - Decimal(str(k)))
        errors.append([dn, dk, dk / Decimal(str(k))])
    result = grade(measured, np.array(predict, dtype=float))
    limits = [Decimal(str(x)) for x in LIMITS]
    mask = [[d <= lim for d, lim in zip(row, limits, strict=True)] for row in errors]
    return dict(result, maximum=np.array(errors, dtype=float).max(axis=0).tolist(),
                passes=mask, joint_count=sum(map(all, mask)))


def monotone_bound(k):
    """Each increase forces two overlapping error intervals for a nonincreasing sequence."""
    k = np.array(k)
    rise = np.maximum(0., np.triu(k[None, :] - k[:, None]))
    return dict(minimum_max_abs=float(rise.max() / 2),
                minimum_max_relative=float((rise / (k[:, None] + k[None, :])).max()))


def common_k(a, b):
    a, b = np.asarray(a)[:, 1], np.asarray(b)[:, 1]
    radii = np.minimum(LIMITS[1], LIMITS[2] * np.stack([a, b]))
    return dict(minimum_max_abs=(abs(a - b) / 2).tolist(),
                minimum_max_relative=(abs(a - b) / (a + b)).tolist(),
                feasible=(abs(a - b) <= radii.sum(axis=0)).tolist())


def fit(source, method):
    algorithm, weighting = METHODS[method]
    result = fit_optical_table(dict(table=source, method=algorithm, weighting=weighting))
    material = result["material"]
    record = {k: result[k] for k in ("table_sha256", "held_out_errors", "checks", "qualified")}
    record.update({k: material[k] for k in ("epsilon_inf", "poles")})
    record["trained_nm"] = [round(s["wavelength_um"] * 1000) for s in result["samples"] if not s["held_out"]]
    band = np.linspace(*material["valid_band_um"], 257)
    model = predict(material, band)
    if min(model[:, 1]) < 0 or any(min(p.values()) <= 0 for p in record["poles"]):
        raise ValueError("Failed positive damped pole check.")
    return material, record


def predict(material, waves):
    """Compare direct evaluator with the forced oscillator state-space equations."""
    result = []
    for wave in waves:
        nk = evaluate_material(material, float(wave))
        f = 1 / wave
        eps = complex(material["epsilon_inf"])
        for p in material["poles"]:
            omega2 = p["resonance_per_um"]**2
            system = [[-1j * f, -1], [omega2, p["gamma_per_um"] - 1j * f]]
            eps += np.linalg.solve(system, [0., p["delta_epsilon"] * omega2])[0]
        result.append([nk["n"], nk["k"]])
        if abs(np.sqrt(eps) - complex(*result[-1])) > 1e-12:
            raise ValueError("Independent forced response differs from the passive material.")
    return np.array(result)


def challenge(source, removed):
    inputs = readings(source)
    keep = [i for i, nm in enumerate(inputs) if nm not in removed]
    subset = dict(source, **{k: [source[k][i] for i in keep] for k in ("wavelength_um", "n", "k")})
    return fit(subset, "refined")


def assess(jellison, schinke, paired, bundle=None):
    cross = json.loads(TRANSFER.read_bytes())
    plan = json.loads(checked(PROTOCOL, cross["parent_sha256"]))
    files = plan["sources"]
    if FitLimits().model_dump() != dict(zip(("max_abs_n", "max_abs_k", "max_relative_k"), LIMITS)):
        raise ValueError("Fit limits changed.")
    def load(name):
        folder = ROOT / "examples/material-fit" if name.endswith(("temperature.json", "295K.json")) else DOC
        return json.loads(checked(folder / name, files[name]))

    old = load("jellison-room-temperature.json")
    other = load("silicon-295K.json")
    original = load("silicon-source-fit.json")["fit"]
    intervals = load("silicon-paired-error-limits.json")["measurements"]
    fresh, legacy = plan["reserved_nm"], plan["legacy_nm"]
    separate = cross["shared_reserved_nm"]
    extended = table(jellison, old, files["jellison-source.yml"], range(635, 841, 5), paired)
    independent = table(schinke, other, cross["Schinke.yml"], separate)
    if set(readings(old)).intersection(fresh) or separate != [w for w in fresh if w % 10 == 0]:
        raise ValueError("Holdout wavelengths changed.")
    y = readings(extended)
    train = [nm for nm in y if nm not in fresh + legacy]
    fitted, control, methods = {}, {}, {}
    for key in METHODS:
        _, baseline = fit(old, key)
        target = original[key]
        if baseline["checks"] != target["checks"] or baseline["table_sha256"] != target["table_sha256"]:
            raise ValueError("Original engineering checks or table changed.")
        for name, value in baseline["held_out_errors"].items():
            np.testing.assert_allclose(value, target["held_out_errors"][name], rtol=1e-8, atol=1e-12)
        control[key] = baseline
        fitted[key], methods[key] = fit(extended, key)
        if methods[key]["trained_nm"] != train:
            raise ValueError("A reserved sample leaked into training.")
    data = np.array([y[w] for w in train])
    def score(waves, truth):
        measured = [truth[w] for w in waves]
        tests = {k: grade(measured, predict(m, np.array(waves) / 1000)) for k, m in fitted.items()}
        linear = linear_grade(measured, waves, train, data)
        return dict(nm=waves, observed_nk=measured, monotone_k=monotone_bound([k for n, k in measured]),
                    linear=linear, **tests)

    transfer = score(separate, readings(independent))
    transfer["common_k"] = common_k([y[w] for w in separate], transfer["observed_nk"])
    removed = plan["diagnostic_nm"]
    specimens = dict(Jellison=old, Schinke=other)
    truth = {key: [readings(src)[w] for w in removed] for key, src in specimens.items()}
    comparison = {}
    for key, src in specimens.items():
        model, fitted_record = challenge(src, removed + ([800] if key == "Jellison" else []))
        result = predict(model, np.array(removed) / 1000)
        comparison[key] = dict(fit=fitted_record, against={k: grade(v, result) for k, v in truth.items()})
    gaps = []
    for i, nm in enumerate(removed):
        row = next(r for r in intervals if r["wavelength_nm"] == nm)
        schinke_max = row["schinke_k_interval_295K"][1]
        gap = max(0., truth["Jellison"][i][1] - row["jellison_propagated_k_limit"] - schinke_max)
        np.testing.assert_allclose(gap, row["gap_between_reported_limits_295K"], rtol=0, atol=1e-15)
        gaps.append(gap)
    if bundle:
        from backend.material_fit_export import fit_bundle
        method, weighting = METHODS["refined"]
        with bundle.open("xb") as stream:
            stream.write(fit_bundle(dict(table=extended, method=method, weighting=weighting)))
    return dict(protocol_sha256=digest(PROTOCOL), transfer_protocol_sha256=digest(TRANSFER),
                amendment_sha256=digest(AMENDMENT),
                versions={name: version(name) for name in ("numpy", "pydantic")}, device="CPU",
                code_sha256={p.name: digest(p) for p in (Path(__file__), ROOT / "backend/material_fit.py",
                    ROOT / "backend/material_fit_refinement.py", ROOT / "backend/geometry_draft.py")},
                criteria=["abs_n", "abs_k", "relative_k"], limits=LIMITS.tolist(), relative_floor=1e-4,
                original=control, extended=methods, reserved=score(fresh, y), legacy=score(legacy, y),
                original_import=dict(missing_nm=[640], eligible=[w != 640 for w in fresh],
                                     available=score([w for w in fresh if w != 640], y)),
                supplemental=score([640], y),
                transfer=transfer, diagnostic=dict(nm=removed, observed_nk=truth, gap_295K=gaps,
                    common_k=common_k(*truth.values()), predictions=comparison))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("jellison", "schinke", "paired", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--bundle", type=Path)
    args = p.parse_args()
    result = assess(args.jellison, args.schinke, args.paired, args.bundle)
    raw = json.dumps(result, indent=2, allow_nan=False).encode() + b"\n"
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(raw, mtime=0) if args.output.suffix == ".gz" else raw)
    for name in ("reserved", "legacy", "transfer"):
        print(name, {k: result[name][k]["maximum"] for k in (*METHODS, "linear")})
