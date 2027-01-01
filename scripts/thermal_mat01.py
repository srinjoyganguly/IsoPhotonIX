"""Digitise two heterodyne traces with registered coverage and q²t tests."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import zlib

import numpy as np

from scripts.check_silicon_intersections import DOC, checked

TRANSFER = "be08719047fa1cc5c70ded511c95a5ef0a08959d79a0b5a8cd5947185dbd3cb1"
OFFSET = "557edd7dfa04e24b288fdeb97591bd7d8952e389ddc6473da5054165342bd1b2"
PIN = "ad8179088d133e22f67daea5fb28c3630237bd0994bb63c86b26d3c45f3f80ad"
PERIODS = [3.2, 10.]
BLOCKS = np.arange(10., 61., 5.)


def groups(index):
    if not len(index):
        return []
    return np.split(index, np.flatnonzero(np.diff(index) > 1)+1)


def axis(ticks, labels):
    locations = np.array([u.mean() for u in groups(ticks)])
    transform = np.poly1d(np.polyfit(locations, labels, 1))
    return transform, max(abs(transform(locations)-labels))


def extract(file):
    spec = json.loads(checked(DOC/"thermal-mat01-readout.json", PIN))
    plan = json.loads(checked(DOC/"thermal-mat01-protocol.json", spec["plan"]))
    raw = checked(file, plan["sha256"])
    obj = re.search(rb"\n169 0 obj.*?stream\n(.*?)endstream", raw, re.S)[1]
    rgb = np.frombuffer(zlib.decompress(obj), np.uint8).reshape(1440, 726, 3)
    time, tx = axis(np.flatnonzero(rgb[877, 85:696, 0] < 150)+85, np.arange(7)*100.)
    signal, ty = axis(np.flatnonzero(rgb[900:1270, 87, 0] < 150)+900, np.arange(5, 0, -1)*.2)
    return rgb, time, signal, [tx, ty]


def trace(rgb, period, alternate):
    if period == PERIODS[0]:
        cols, rows = range(98, 147), np.arange(940, 1321)
        colour, distance = [59, 60, 60], 9 if alternate else 6
    else:
        cols, rows = range(174, 603), np.arange(940, 1336)
        colour, distance = [51, 68, 148], 42 if alternate else 30
    x, y, absent, multiple = [], [], [], []
    for column in cols:
        delta = abs(rgb[rows, column].astype(int)-colour).max(axis=1)
        match = rows[delta <= distance]
        parts = groups(match)
        if not parts:
            absent.append(column)
            continue
        if len(parts) > 1:
            multiple.append(column)
        x.append(column)
        y.append(np.median(match if alternate else max(parts, key=len)))
    return np.array(x), np.array(y), dict(absent=absent, multiple=multiple)


def observe(x, t, y, edges):
    """Use segment integrals, explicitly marking gaps and overhangs."""
    status, areas = [], []
    for a, b in zip(edges, edges[1:]):
        if a < t[0] or b > t[-1]:
            status.append("X")
            areas.append(np.nan)
            continue
        support = (t[1:] > a) & (t[:-1] < b)
        jump = max(np.diff(x)[support])
        if jump > 5:
            status.append("X")
            areas.append(np.nan)
            continue
        status.append("g" if jump > 1 else "o")
        nodes = np.r_[a, t[(t > a) & (t < b)], b]
        areas.append(np.trapezoid(np.interp(nodes, t, y), nodes)/(b-a))
    if not areas[0] > 0:
        raise ValueError("No positive reference block")
    return np.array(areas[1:])/areas[0], "".join(status)


def predictions(period, D, power):
    # 1 cm²/s = 0.1 µm²/ns. Equal-duration blocks cancel the common integral factor.
    edges = BLOCKS*(period/PERIODS[0])**2
    rate = (2*np.pi/period)**2 * .1 * D * power
    result = np.exp(-rate*(edges[1:-1]-edges[0]))
    nodes, weights = np.polynomial.legendre.leggauss(12)
    step = np.diff(edges)
    check = np.exp(-rate*(edges[:-1, None]+step[:, None]*(1+nodes)/2)) @ weights
    np.testing.assert_allclose(result, check[1:]/check[0], rtol=1e-12, atol=1e-14)
    return result


def compare(x, y):
    error = abs(x-y)
    return dict(maximum=float(np.nanmax(error)) if np.isfinite(error).any() else None,
                masks=["".join("." if not np.isfinite(v) else "+" if v <= .05 else "-" for v in row)
                       for row in error.reshape(-1, 9)])


def contrast(values):
    """Affine-invariant ratios. Exclude the second calibration from the tests."""
    reference = values[..., 5:6]
    if not np.all(reference < 1):
        raise ArithmeticError("No positive signal contrast")
    result = (values-reference)/(1-reference)
    result[..., 5] = np.nan
    return result


def scale_bounds(measured, prediction):
    if not np.all(prediction < 1):
        raise ValueError("Expected strictly decaying model")
    lo = np.nanmax((1-measured-.05)/(1-prediction))
    hi = np.nanmin((1-measured+.05)/(1-prediction))
    return dict(lo=lo, hi=hi, possible=bool(lo <= hi and hi > 0))


def transient(period, D, size):
    from scripts import heat_volume
    spacing = 4*size
    dt = 5*(period/PERIODS[0])**2/spacing
    shape = np.cos(np.pi*(np.arange(size)+.5)/(2*size))
    cap = 1.64e6*(1-.337)
    data = heat_volume.solve([period/4, 1, .34], np.zeros((size, 1, 1)), cap*D*1e-4, cap,
                             300+shape[:, None, None], [300]*6, [0, np.inf, 0, 0, 0, 0],
                             dt*1e-9, 12*spacing)
    u = (data["temperature_k"][:, :, 0, 0]-300) @ shape/(shape@shape)
    flux = data["outward_w"].sum(axis=1)
    balance = abs(flux+data["storage_w"]).sum()/abs(flux).sum()
    diff = max(abs(u-np.exp(-data["time_s"]*(2*np.pi/(period*1e-6))**2 * D*1e-4)))
    errors = []
    for power in (1, 2):
        blocks = np.array([np.trapezoid(u[i:i+spacing+1]**power)
                           for i in range(2*spacing, 12*spacing, spacing)])
        errors.append(max(abs(blocks[1:]/blocks[0]-predictions(period, D, power))))
    return [diff, balance, *errors]


def previous(file):
    from scripts import score_grating_si30 as old
    g = old.f
    plan = json.loads(checked(DOC/"thermal-mat01-transfer.json", TRANSFER))
    if (plan["prior"] != OFFSET or
            list(map(g.digest, (old.__file__, g.__file__, file))) != plan["input"]):
        raise ValueError("Changed transfer control")
    t, y = old.trace(file)
    readings = []
    for dt in (-1, 0, 1):
        a = np.array([old.mean(t, y, x+dt, x+dt+40) for x in g.TIMES])
        if not a[0] > a[6]:
            raise ValueError("No measured contrast")
        values = (a[1:]-a[6])/(a[0]-a[6])
        values[5] = np.nan
        for base in (600, 800):
            background = old.mean(t, y, base+dt, base+dt+200)
            if np.isfinite(background):
                reference = contrast((a[1:]-background)/(a[0]-background))
                np.testing.assert_allclose(reference, values, atol=1e-13, rtol=0)
        readings.append(values)
    measured = np.stack(readings)

    def evaluate(power):
        def curve(k):
            return contrast(np.exp(-40*power*np.arange(1, 10)/g.tau(k)))

        lo, hi = np.sort([curve(109), curve(163)], axis=0)
        lower = np.nanmax(np.maximum(0, np.maximum(lo-measured, measured-hi)))
        upper = np.nanmax(np.maximum(abs(lo-measured), abs(measured-hi)))
        return dict(cases=[compare(measured, curve(k)) for k in (109,136,163,108)],
                    interval=[lower-1e-12, upper+1e-12])
    return [evaluate(p) for p in (1, 2)]


def assess(file, earlier):
    import scipy
    from scripts import heat_volume
    if json.loads(checked(DOC/"thermal-mat01-offset.json", OFFSET))["input"] != PIN:
        raise ValueError("Changed comparison")
    rgb, time, signal, errors = extract(file)
    output = dict(pin=PIN, offset=OFFSET, script=sha256(Path(__file__).read_bytes()).hexdigest(),
                  numpy=np.__version__, axis_max=errors)
    for alternate in (False, True):
        rows, signals = [], []
        for period in PERIODS:
            x, y, record = trace(rgb, period, alternate)
            edge = BLOCKS*(period/PERIODS[0])**2
            curves, support = zip(*(observe(x, time(x), signal(y), edge+s) for s in (-1, 0, 1)))
            values = np.stack(curves)
            models = [predictions(period, D, power) for D in (.18, .15) for power in (1, 2)]
            record.update(support=support, tests=[compare(values, pred) for pred in models],
                          contrast=[compare(contrast(values), contrast(pred)) for pred in models],
                          scale=[scale_bounds(values, pred) for pred in models])
            rows.append(record)
            signals.append(values)
        output["alternate" if alternate else "main"] = dict(
            periods=rows, scaling=compare(signals[0][:, None], signals[1]),
            contrast=compare(contrast(signals[0][:, None]), contrast(signals[1])))
    numeric = [[transient(p, d, n) for n in (32,64)] for p in PERIODS for d in (.18, .15)]
    valid = all(b[0] <= .001 and a[0] >= 1.75*b[0] and max(a[1],b[1]) <= 1e-8
                and max(b[2:]) <= .001 for a, b in numeric)
    output.update(transfer=TRANSFER, earlier=previous(earlier), numeric=numeric, valid=valid,
                  scipy=scipy.__version__, solver=sha256(Path(heat_volume.__file__).read_bytes()).hexdigest())
    return output


if __name__ == "__main__":
    result = assess(Path(sys.argv[1]), Path(sys.argv[2]))
    with Path(sys.argv[3]).open("xb") as stream:
        stream.write(gzip.compress(json.dumps(result, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
