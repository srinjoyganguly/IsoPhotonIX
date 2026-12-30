"""Read-only downstream E and H comparisons. See docs/verification/meep-volume52.md."""
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scripts import fine52 as study


def points(n):
    return (np.indices((n,2*n,2*n), dtype=float)+.5)/n + np.array([1,-1,-1])[:,None,None,None]


def sample(field, r, xyz):
    from scipy.ndimage import map_coordinates
    if field.shape != (8*r,4*r,4*r):
        raise ValueError("Expected XYZ grid")
    indices = (xyz + np.array([4,2,2])[:,None,None,None])*r - .5
    return map_coordinates(field, indices, order=1, mode="constant", cval=np.nan)


def vector(r, name, xyz):
    root = study.d.HOME/f"fine{r}-cpu"
    return np.stack([sample(np.load(root/f"{name}{a}.npy", mmap_mode="r"), r, xyz) for a in "xyz"])


def score(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.any(b):
        raise ValueError("Invalid fields")
    ratio = np.linalg.norm(a-b)/np.linalg.norm(b)
    square = abs(np.sum(a*a)/np.sum(b*b)-1)
    return float(ratio), float(square), bool(max(ratio,square) <= .05)


def main():
    plan = study.PLAN.with_name("meep-volume52.md")
    if study.d.digest(plan) != "3c438bdb7cb79f3db80442722ea349d679f52e8ac5e7a67b15c4e04ef6932d95":
        raise ValueError("Changed protocol")
    with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
        out = Path(tmp)/"repeat.gz"
        study.evaluate(study.case(), out)
        prior = plan.with_name("meep-52.json.gz")
        if study.d.digest(prior) != "e49ae2547590fbf946eee8cbcd2ed6afde927943d8ea72ca84073d8379b58d47":
            raise ValueError("Changed baseline")
        if json.loads(gzip.decompress(out.read_bytes())) != json.loads(gzip.decompress(prior.read_bytes())):
            raise ValueError("Different receipts")
    for n in (40,80):
        xyz = points(n)
        for name in "EH":
            b = vector(52, name, xyz)
            for r in (40,44,48):
                print(n, name, r, *score(vector(r,name,xyz), b))


if __name__ == "__main__":
    main()
