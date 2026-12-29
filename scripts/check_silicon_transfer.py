"""Score the registered 295 K transmission comparison using a local Table 1 transcript.

Input CSV has LF endings and columns nm,k,alpha_cm_inverse,expanded_percent.
Include only 740 through 840 nm in 10 nm steps, with k to five decimal places,
integer absorption and one decimal place for uncertainty. No derived n values.
"""
import argparse
import csv
import gzip
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from scripts.check_silicon_reserved import DOC, ROOT, checked, digest, fit, predict

PROTOCOL = DOC / "silicon-transfer-295-protocol.json"
TRANSCRIPT = "9a41bb7eb28472c7bdfcc2ddeb39720d162969bdf36b625bb9a96df87f54f3d6"
SOURCE = "H. Wang, X. Liu and Z. M. Zhang, Int. J. Thermophys. 34, 213–225 (2013), Table 1 and §2.3."
DOI = "https://doi.org/10.1007/s10765-013-1414-2"


def read_table(path):
    lines = checked(path, TRANSCRIPT).splitlines()
    names = ("nm", "k", "alpha_cm_inverse", "expanded_percent")
    rows = list(csv.DictReader(lines))
    if tuple(rows[0]) != names:
        raise ValueError("Invalid columns.")
    values = np.asarray([[float(row[n]) for n in names] for row in rows])
    if not np.isfinite(values).all() or values.min() <= 0:
        raise ValueError("Invalid measured values.")
    wave, k, alpha, pct = values.T
    np.testing.assert_array_equal(wave, np.arange(740, 841, 10))
    # Both columns are printed to three significant figures. Test whether the
    # rounded intervals intersect, independent of the experimental uncertainty.
    scale = wave * 1e-7 / (4 * np.pi)
    half_digit = np.where(alpha >= 1000, 5., .5)
    if np.any(abs(alpha * scale - k) > half_digit * scale + .000005):
        raise ValueError("Printed k and alpha are inconsistent after rounding.")
    return wave.astype(int), k, pct / 100, float(max(abs(k - alpha * scale)))


def score(truth, predicted, uncertainty):
    actual, p, u = [np.asarray(x, dtype=float) for x in (truth, predicted, uncertainty)]
    if (actual.ndim != 1 or not actual.size or actual.shape != p.shape or p.shape != u.shape
            or not np.isfinite([actual, p, u]).all() or min(actual) <= .0001 or min(p) < 0
            or min(u) <= 0 or max(u) >= 1):
        raise ValueError("Incomplete or invalid extinction data.")

    def passed(v):
        error = abs(p - v)
        return np.stack([error <= .0005, error / v <= .15], axis=-1)

    error = abs(p - actual)
    # Relative expanded uncertainty of alpha maps directly to k at fixed wavelength.
    masks = passed(actual)
    ends = passed(actual * (1-u)) & passed(actual * (1+u))
    return dict(predicted_k=p.tolist(), signed_delta_k=(p-actual).tolist(),
                relative_error=(error / actual).tolist(), max_absolute=float(error.max()),
                max_relative=float(max(error / actual)), joint=int(masks.all(axis=1).sum()),
                central_absolute_relative=masks.tolist(), both_endpoints=ends.tolist(),
                throughout=int(ends.all(axis=1).sum()), in_expanded_interval=(error <= actual*u).tolist())


def absorption_models(train, k, test):
    """Fit only sliced training rows. No material is exported from this regression."""
    if (len(train) < 3 or k.shape != train.shape or min(k) <= 0 or np.any(np.diff(train) <= 0)
            or not min(train) < min(test) <= max(test) < max(train) or np.intersect1d(train, test).size):
        raise ValueError("Use strictly bracketed, disjoint wavelengths.")
    alpha = k * (4*np.pi) / (train * 1e-7)
    # Inverse wavelength in µm^-1, absorption in cm^-1.
    x, y = 1000 / train, np.sqrt(alpha)
    design = np.column_stack([x, np.ones_like(x)])
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    predicted = slope * 1000 / test + intercept
    if min(predicted) <= 0:
        raise ValueError("Fitted amplitude left the positive branch.")
    # Direct covariance formula as a second solution of the two normal equations.
    b = np.dot(x-x.mean(), y-y.mean()) / np.dot(x-x.mean(), x-x.mean())
    np.testing.assert_allclose(y.mean()+b*(1000/test-x.mean()), predicted, rtol=1e-13)
    return dict(root_absorption=predicted**2 * (test * 1e-7) / (4*np.pi),
                linear_k=np.interp(test, train, k))


def assess(path):
    plan = json.loads(PROTOCOL.read_bytes())
    wave, k, rel, defect = read_table(path)
    transfer = {}
    for file, expected in plan["inputs"].items():
        table = json.loads(checked(ROOT / "examples/material-fit" / file, expected))
        material, record = fit(table, "refined")
        lo, hi = material["valid_band_um"]
        take = (wave >= round(1000*lo)) & (wave <= round(1000*hi))
        nm = wave[take]
        np.testing.assert_array_equal(nm, wave[6:] if file == "silicon-295K.json" else wave)
        result = predict(material, nm/1000)
        transfer[file] = dict(nm=nm.tolist(), fit=record,
                              scores=score(k[take], result[:, 1], rel[take]))

    def regression(stop):
        train = np.arange(0, stop, 2)
        test = np.arange(1, stop, 2)
        predictions = absorption_models(wave[train], k[train], wave[test])
        return dict(train_nm=wave[train].tolist(), test_nm=wave[test].tolist(),
                    **{key: score(k[test], p, rel[test]) for key, p in predictions.items()})

    return dict(schema="isophotonix-silicon-transfer-295-result-v1", source=SOURCE, doi=DOI,
                scope=("Transmission on boron-doped Czochralski silicon. Table 1 uses a 14.3 µm "
                       "wafer through 830 nm in this band and a 110 µm wafer at 840 nm. Real index "
                       "from Geist excluded. Expanded 95% absorption limits vary only the reference, "
                       "holding each prediction fixed. No assumption of independent errors. "
                       "The one-wafer sensitivity was added after reading the methods and table."),
                protocol=digest(PROTOCOL), transcript=TRANSCRIPT, reducer=digest(Path(__file__)),
                fitter=digest(ROOT / "backend/material_fit.py"), numpy=version("numpy"),
                scorer=digest(Path(__file__).with_name("check_silicon_reserved.py")),
                alpha_max_abs_k_difference=defect, transfer=transfer,
                registered_mixed_wafers=regression(11), posthoc_one_wafer=regression(9))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report = assess(a.table)
    with a.output.open("xb") as output:
        output.write(gzip.compress(json.dumps(report, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    print(json.dumps(report, ensure_ascii=False))
