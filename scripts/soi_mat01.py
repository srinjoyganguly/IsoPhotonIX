"""Replay the registered frozen silicon transfer and within-film holdouts."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from platform import python_version

import numpy as np
import pydantic

from scripts.check_silicon_reserved import DOC, ROOT, checked, digest, fit, predict

PLAN = "f9babf49122c399be71f249067f8e589347ea33fc71d904ccebbcf458ed9a006"
ANCHORS = np.array([.810, .830])
FORECAST = "0aa93cb1aee0e80bdd22e6ba6658020fab6a65df1a009fdc6706909cb4a255fc"


def load(path):
    """Extract only the wavelength grid before binding predictions."""
    spec = json.loads(checked(DOC/"soi-mat01-protocol.json", PLAN))
    block = checked(path, spec["target"]).split("data: |")[1].strip().splitlines()
    wave = np.array([float(line.split()[0]) for line in block])
    if len(wave) != 216 or not np.all(np.diff(wave) > 0):
        raise ValueError("Unexpected SOI grid")
    return spec, wave, block


def interpolate(x, y, query):
    if not np.all(np.diff(x) > 0) or min(query) < min(x) or max(query) > max(x):
        raise ValueError("Expected increasing coverage")
    return np.column_stack([np.interp(query, x, v) for v in y.T])


def forecast(spec, wave):
    source = DOC/"silicon-transfer-295.json.gz"
    if digest(source) != spec["inputs"][source.name]:
        raise ValueError("Changed historical fit")
    with gzip.open(source) as f:
        fits = json.load(f)["transfer"]
    out = {}
    for tag, name in (("J", "jellison-room-temperature.json"), ("S", "silicon-295K.json")):
        table = json.loads(checked(ROOT/"examples/material-fit"/name, spec["inputs"][name]))
        x = np.array(table["wavelength_um"])
        y = np.column_stack((table["n"], table["k"]))
        old = fits[name]["fit"]
        material = dict(id="prior", name=table["name"], source=table["source"],
                        notes="Frozen coefficients", model="lorentz", reference_wavelength_um=.81,
                        valid_band_um=x[[0, -1]].tolist(), epsilon_inf=old["epsilon_inf"], poles=old["poles"])
        grid = np.r_[wave[(x[0] <= wave) & (wave <= x[-1])], ANCHORS]
        out[tag] = (grid, predict(material, grid), interpolate(x, y, grid))
    return out


def bind(out):
    # Hash rounded forecasts to tolerate last-bit platform variation. Grade full precision.
    data = {k: [a.round(13).tolist() for a in row] for k, row in out.items()}
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def score(target, estimate):
    if (target.shape != estimate.shape or target.ndim != 2 or target.shape[1] != 2
            or not target.size or not np.isfinite([target, estimate]).all()
            or np.any(np.minimum(target, estimate) < 0)):
        raise ValueError("Invalid optical constants")
    dn, dk = abs(estimate-target).T
    k = target[:, 1]
    eligible = k > .0001
    rel = dk[eligible]/k[eligible]
    joint = (dn <= .01) & (dk <= .0005)
    joint[eligible] &= rel <= .15

    def mask(x):
        return "".join("+" if p else "-" for p in x)

    rel_mask = np.full(len(k), ".")
    rel_mask[eligible] = np.where(rel <= .15, "+", "-")
    return dict(maximum=[max(dn), max(dk), max(rel, default=None)],
                n=mask(dn <= .01), k=mask(dk <= .0005), relative="".join(rel_mask),
                joint=mask(joint), joint_count=int(joint.sum()))


def local(x, y):
    hold = np.arange(len(x)) % 3 == 1
    hold[[0, -1]] = False
    out = dict(nm=nm(x[hold]), linear=score(y[hold], interpolate(x[~hold], y[~hold], x[hold])))

    def table(data):
        return dict(name="SOI 25 C", temperature_K=298., source="https://doi.org/10.1063/5.0276240",
                    wavelength_um=x.tolist(), n=data[:, 0].tolist(), k=data[:, 1].tolist())

    dummy = y.copy()
    dummy[hold] = [4.1, .01]
    for method in ("fixed", "refined"):
        mat, record = fit(table(y), method)
        other, _ = fit(table(dummy), method)
        prediction = predict(mat, x[hold])
        np.testing.assert_array_equal(prediction, predict(other, x[hold]))
        result = score(y[hold], prediction)
        if record["qualified"] != (result["joint_count"] == sum(hold)):
            raise ValueError("Application and replay disagree")
        out[method] = dict(**result, epsilon_inf=mat["epsilon_inf"], poles=mat["poles"])
    return out


def nm(grid):
    return (1000*grid).round(7).tolist()


def assess(path):
    spec, wave, block = load(path)
    forecasts = forecast(spec, wave)
    if bind(forecasts) != FORECAST:
        raise ValueError("Changed predictions")
    fit_path = ROOT/"backend"
    receipt = dict(plan=PLAN, forecast=FORECAST, generator=digest(Path(__file__)), numpy=np.__version__,
                   python=python_version(), pydantic=pydantic.__version__,
                   control=digest(Path(__file__).with_name("check_silicon_reserved.py")),
                   code={p: digest(fit_path/p) for p in
                         ("geometry_draft.py", "material_fit.py", "material_fit_refinement.py")})
    take = (.740 <= wave) & (wave <= .960)
    x = wave[take]
    y = np.loadtxt([v for v, keep in zip(block, take, strict=True) if keep])[:, 1:]
    i = np.searchsorted(x, ANCHORS)
    anchors = dict(nm=nm(ANCHORS), below_nm=nm(x[i-1]), above_nm=nm(x[i]))
    targets = dict(wavelength=interpolate(x, y, ANCHORS),
                   energy=interpolate(-1/x, y, -1/ANCHORS), below=y[i-1], above=y[i])
    for key, (grid, passive, linear) in forecasts.items():
        indices = np.searchsorted(x, grid[:-2])
        np.testing.assert_array_equal(x[indices], grid[:-2])
        for name, predicted in ((key+"_fit", passive), (key+"_table", linear)):
            anchors[name] = {k: score(v, predicted[-2:]) for k, v in targets.items()}
            for band, keep in (("short", x < .8), ("common", (.8 <= x) & (x <= .84)), ("long", x > .84)):
                hits = keep[indices]
                if hits.any():
                    np.testing.assert_array_equal(grid[:-2][hits], x[keep])
                    data = receipt.setdefault(band, dict(nm=nm(x[keep])))
                    data[name] = score(y[keep], predicted[:-2][hits])
    return dict(**receipt, anchors=anchors, local=local(x[x <= .84], y[x <= .84]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = json.dumps(assess(args.data), allow_nan=False, separators=(",", ":")).encode()
    with args.output.open("xb") as output:
        output.write(gzip.compress(raw, mtime=0))
