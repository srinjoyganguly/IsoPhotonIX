"""Replay the registered frozen silicon transfer and within-film holdouts."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    spec, wave, _ = load(args.data)
    if bind(forecast(spec, wave)) != FORECAST:
        raise ValueError("Changed predictions")
    print(FORECAST)
