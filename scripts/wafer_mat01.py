"""Whole-die tests on measured IME racetracks. Read matrices only from the pinned archive."""
from collections import defaultdict
import gzip
import hashlib
import io
from itertools import combinations
import json
from math import sqrt
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from scripts.check_silicon_intersections import DOC, checked

PLAN = "e4c07c7b571433b9f574103a7cc8c088b94b802372332daadf4ee1573cc57f46"
DEVICES = range(399, 460)
CHOICE = {"joint": [443,442,444], "product": [443,442,444], "compact": [444,445,446]}


def dips(x):
    """Indices relative to 1550 nm, in 10 pm units. Verify with a separate filter."""
    from scipy.ndimage import minimum_filter1d
    if x.shape != (10001,) or not np.isfinite(x).all():
        raise ValueError("Invalid detector readings")
    j = np.arange(6500, 7501)
    candidates = j[x[j] == minimum_filter1d(x, size=21)[j]]
    found = []
    for i in candidates:
        if sum(x[i-10:i+11] == x[i]) != 1:
            continue
        shoulder = min(np.median(x[i-70:i-49]), np.median(x[i+50:i+71]))
        if shoulder >= max(x[i]+3, max(x[i-1], x[i+1])+1):
            found.append(i-7000)
    w = np.lib.stride_tricks.sliding_window_view(x, 21)
    unique = (w[j-10] <= x[j, None]).sum(axis=1) == 1
    k = j[unique]
    for d in (-70, 50):
        med = np.sort(w[k+d], axis=1)[:, 10]
        k = k[(med >= x[k]+3) & (med >= x[k+1]+1) & (med >= x[k-1]+1)]
    if found != (k-7000).tolist():
        raise ArithmeticError("Dip filters disagree")
    return found


def read(path, training):
    from scipy.io import loadmat
    spec = json.loads(checked(DOC/"wafer-mat01-protocol.json", PLAN))
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("Archive changed")
    series = defaultdict(dict)
    xy = {}
    with ZipFile(path) as z:
        for f in sorted(z.namelist()):
            if not f.startswith("IME_A4_2015_02/") or not f.endswith(".mat"):
                continue
            repeat = "second measurement run" in f
            die = int(f.split("/")[1+repeat][3:])
            if training != (die % 2 == 1 and not repeat):
                continue
            key = -die if repeat else die
            dev = int(f[-7:-4])
            if "20_Oct_2016_17_07_26" in f:
                key = 0
            data = loadmat(io.BytesIO(z.read(f)), simplify_cells=True)
            m, scan = data["metadata"], data["scandata"]
            point = [m["gds_x_coord"], m["gds_y_coord"]]
            if (dev not in DEVICES or dev in series[key] or m["device"]+".mat" != f.split("/")[-1]
                    or xy.setdefault(dev, point) != point):
                raise ValueError(f"Inconsistent site {key}/{dev}")
            np.testing.assert_allclose(scan["wavelength"], np.arange(148000, 158001)*1e-11,
                                       rtol=0, atol=1e-15)
            p = scan["power"]
            series[key][dev] = [dips(p), dips(np.convolve(p, [.25,.5,.25], "same"))]
    if (len(series) != (16 if training else 23) or any(
            set(row) != ({436,437,440} if d == 0 else set(DEVICES)) for d, row in series.items())):
        raise ValueError("Incomplete die")
    return series, np.array([xy[i] for i in DEVICES])


def targets(rows, pilot):
    """Return n_dies × n_devices common successes for a given pilot."""
    def one(row):
        passed = []
        for i in (0, 1):
            centre = 0 if pilot is None else min(
                [x for x in row[pilot][i] if abs(x) <= 400], key=lambda x: (abs(x),x), default=None)
            passed.append([centre is not None and any(abs(x-centre) <= 30 for x in row[d][i])
                           for d in DEVICES])
        return np.logical_and(*passed)
    return np.array([one(row) for row in rows])


def optimise(train, coords):
    # Squared distances in hundredths of a layout coordinate unit.
    c = np.rint(coords*100).astype(np.int64)
    np.testing.assert_allclose(c, coords*100, atol=1e-8, rtol=0)
    r2 = np.sum((c[:, None]-c)**2, axis=-1)
    best = {}
    for i, pilot in enumerate(DEVICES):
        z = targets(train.values(), pilot).astype(int)
        pairs = z.T@z
        b = pairs.diagonal()
        for j,k in combinations([x for x in range(len(b)) if x != i], 2):
            diameter = max(r2[i,j], r2[i,k], r2[j,k])
            ids = [pilot, DEVICES[j], DEVICES[k]]
            for label,v in (("joint",pairs[j,k]), ("product",b[j]*b[k]/max(1,b[i])), ("compact",0)):
                candidate = (-float(v),int(diameter),ids)
                best[label] = min(candidate, best.get(label,candidate))
    return {label: value[2] for label,value in best.items()}


def train(path):
    data, xy = read(path, True)
    return data, xy, optimise(data, xy)


if __name__ == "__main__":
    data, _, choice = train(Path(sys.argv[1]))
    if choice != CHOICE:
        raise ValueError("Training selection changed")
    print(sorted(data), json.dumps(choice))
