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
GRID = '5045090a1deab046d17f4d496420fa3b7051723bbf04cb6783576ef8fb4cc8d7'
DEVICES = range(399, 460)
CHOICE = {"joint": [443,442,444], "product": [443,442,444], "compact": [444,445,446]}


def dips(x):
    """Indices relative to 1550 nm, in 10 pm units. Verify with a separate filter."""
    from scipy.ndimage import minimum_filter1d
    if x.shape != (1201,) or not np.isfinite(x).all():
        raise ValueError("Invalid detector readings")
    j = np.arange(100, 1101)
    candidates = j[x[j] == minimum_filter1d(x, size=21)[j]]
    found = []
    for i in candidates:
        if sum(x[i-10:i+11] == x[i]) != 1:
            continue
        shoulder = min(np.median(x[i-70:i-49]), np.median(x[i+50:i+71]))
        if shoulder >= max(x[i]+3, max(x[i-1], x[i+1])+1):
            found.append(i-600)
    w = np.lib.stride_tricks.sliding_window_view(x, 21)
    unique = (w[j-10] <= x[j, None]).sum(axis=1) == 1
    k = j[unique]
    for d in (-70, 50):
        med = np.sort(w[k+d], axis=1)[:, 10]
        k = k[(med >= x[k]+3) & (med >= x[k+1]+1) & (med >= x[k-1]+1)]
    if found != (k-600).tolist():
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
            label = m["coord_file_line"].split(",")
            if (label[2:4] != ["TE", "1550"] or int(label[5].split("_")[-1]) != dev
                    or list(map(float, label[:2])) != point or dev not in DEVICES
                    or dev in series[key] or m["device"]+".mat" != f.split("/")[-1]
                    or xy.setdefault(dev, point) != point):
                raise ValueError(f"Inconsistent site {key}/{dev}")
            low, step, n = (1520, 1, 50001) if repeat else (1500 if key == 0 else 1480, 10, 10001)
            np.testing.assert_allclose(scan["wavelength"], (low*1000+step*np.arange(n))*1e-12,
                                       rtol=0, atol=1e-15)
            p = scan["power"][np.arange((1544-low)*1000, (1556-low)*1000+1, 10)//step]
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


def wilson(k, n):
    z = 1.959963984540054
    p = k/n
    return max(0., (p+z*z/(2*n)-z*sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n))


def score(data, ids):
    p, j, k = ids
    y = targets([data[d] for d in sorted(data)], p)
    a, b = y[:, j-399], y[:, k-399]
    both = a & b
    lower = wilson(int(sum(both)), len(y))
    return dict(masks=["".join("+" if flag else "-" for flag in r) for r in (a,b,both)],
                count=int(sum(both)), lower=lower, passed=lower >= .98)


def assess(path):
    import scipy
    if json.loads(checked(DOC/"wafer-mat01-grid.json", GRID))["plan"] != PLAN:
        raise ValueError("Grid mismatch")
    trained, coords, choice = train(path)
    if choice != CHOICE:
        raise ValueError("Selection changed before scoring")
    other, xy = read(path, False)
    np.testing.assert_array_equal(coords, xy)
    early = other.pop(0)
    held = {k:v for k,v in other.items() if k > 0}
    repeat = {-k:v for k,v in other.items() if k < 0}
    if sorted(repeat) != [2,3,5,6] or set(trained) & set(held):
        raise ValueError("Die assignment")
    primary = {**trained, **held}
    arms = dict(choice, fixed=[None]+choice["joint"][1:])
    rows = {}
    for name, data in (("train", trained), ("held", held), ("repeat", repeat)):
        rows[name] = dict(dies=sorted(data), empty=[sum(not d[i] for row in data.values()
                          for d in row.values()) for i in (0,1)],
                          **{key:score(data, ids) for key, ids in arms.items()})
    pairs = []
    for group in (primary,repeat):
        pairs.append(targets([group[d] for d in (2,5,6)], choice["joint"][0]))
    a,b = pairs
    prior = targets([{**primary[2], **early}], choice["joint"][0])[0]
    return dict(plan=PLAN, grid=GRID, choice=choice, rows=rows, numpy=np.__version__, scipy=scipy.__version__,
                changes=(a!=b).sum(axis=1).tolist(), duplicates=[int(prior[d-399] != a[0,d-399])
                    for d in sorted(early)], code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == "__main__":
    result = assess(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("xb") as out:
        out.write(gzip.compress(json.dumps(result, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
