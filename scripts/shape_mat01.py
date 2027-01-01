"""Exact necessary shape tests on Lorentz fits to the printed Jellison centres.

Floating LP chooses columns or candidate coefficients only. Certificates use
rational arithmetic throughout. The pass case is just a polynomial relaxation.
"""
from fractions import Fraction as F
from functools import reduce
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT/"docs/verification"
PIN = "2cb6b253b7c6772a660b2b5149419ba366bfa357a38a5c38c8dc4cf3b18f0618"
ORIGINAL = "0a5754e04b1f992323ac256a5fefc0a33b9af9f0c7ff94af4e6ef679d61e7fe7"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source():
    def read(path, pin):
        if digest(path) != pin:
            raise ValueError("Input changed")
        return json.loads(path.read_bytes(), parse_float=F)

    plan = read(DOC/"shape-mat01-plan.json", PIN)
    protocol = read(DOC/"silicon-source-fit-protocol.json", plan["parent"])
    table = read(ROOT/"examples/material-fit/jellison-room-temperature.json", plan["source"])
    old = read(DOC/"silicon-source-fit.json", ORIGINAL)
    data = list(zip(*(table[k] for k in ("wavelength_um", "n", "k")), strict=True))
    if (table["transcription_sha256"] != protocol["sha256"] or
            [x[0]*1000 for x in data] != list(range(740, 841, 5))):
        raise ValueError("Source or grid")
    held = [x[0] for x in data[1::3]]
    if any(v["held_out_wavelength_um"] != held for v in old["fit"].values()):
        raise ValueError("Wrong split")
    return data


def bounds(row, rounding):
    wave, n, k = row
    dn, dk = F(20+int(rounding), 2000), F(1+int(rounding), 2000)
    if k-dk <= F(1, 10000) or (k-F(int(rounding), 2000))*F(15, 100) <= F(1, 2000):
        raise ValueError("Check k eligibility")
    lo = wave*(n-dn)*(k-dk)
    hi = wave*(n+dn)*(k+dk)
    return lo, hi, (n-dn)**2-(k+dk)**2, (n+dn)**2-(k-dk)**2


def constraints(data, m, rounding, both):
    # Unknown Q, 1000 lambda n k Q, and optionally (Re epsilon - 13.5) Q.
    # An additive offset on the lower-degree loss numerator would change its degree.
    size = 2*m+1
    count = 5 if both else 3
    matrix = []
    for row in data:
        t = (1/row[0]**2-F(13,8))*4
        a, b, c, d = bounds(row, rounding)
        basis = np.array([t**j for j in range(size)], dtype=object)
        q, h, u = np.full((3, size*(3 if both else 2)-2), F(0), dtype=object)
        q[:size] = basis
        h[size:2*size-2] = basis[:-2]
        h = h/1000
        matrix.extend([q, 1000*(h-a*q), 1000*(b*q-h)])
        if both:
            u[2*size-2:] = basis
            u = u+F(27,2)*q
            matrix.extend([u-c*q, d*q-u])
    return np.stack(matrix), count


def rational_solution(matrix, rhs):
    # Recover an independent support with one exact solution, or decline.
    system = np.column_stack((matrix, np.asarray(rhs, dtype=object))).tolist()
    n, k = matrix.shape
    for col in range(k):
        row = next((j for j in range(col, n) if system[j][col]), None)
        if row is None:
            raise ArithmeticError("Dependent support")
        system[col], system[row] = system[row], system[col]
        pivot = system[col][col]
        unit = [F(v)/pivot for v in system[col]]
        for j in range(n):
            coeff = system[j][col]
            if coeff:
                system[j] = [a-coeff*b for a,b in zip(system[j], unit)]
        system[col] = unit
    sol = np.asarray([v[-1] for v in system[:k]], dtype=object)
    if any(matrix@sol != rhs):
        raise ArithmeticError("Inconsistent support")
    return sol


def certificate(a, step, support):
    strict = np.array([F(int(j % step == 0)) for j in range(len(a))], dtype=object)
    system = np.vstack((a.T, strict))
    rhs = np.array([F(0)]*a.shape[1]+[F(1)], dtype=object)
    values = rational_solution(system[:, support], rhs)
    if min(values) < 0:
        raise ArithmeticError("Negative multiplier")
    total = math.lcm(*(x.denominator for x in values))
    integers = [int(x*total)*(1000 if j%step in (1,2) else 1) for j,x in zip(support, values)]
    gcd = reduce(math.gcd, integers)
    return {int(j):v//gcd for j,v in zip(support, integers) if v}


def valid(a, step, coeff):
    values = a@np.array(coeff, dtype=object)
    return min(values) >= 0 and min(values[::step]) > 0


def lp(*args, **kwargs):
    from scipy.optimize import linprog, OptimizeWarning
    with warnings.catch_warnings():
        # SciPy forwards the single-thread setting to HiGHS.
        warnings.filterwarnings("ignore", "Unrecognized options detected.*threads", OptimizeWarning)
        return linprog(*args, method="highs-ds", options={
            "threads":1, "primal_feasibility_tolerance":1e-9,
            "dual_feasibility_tolerance":1e-9}, **kwargs)


def decide(a, step):
    b = np.array(a, dtype=float)
    rows, cols = b.shape
    q = (np.arange(rows) % step == 0)
    dual = lp(np.ones(rows), A_eq=np.vstack((b.T, q)), b_eq=np.r_[np.zeros(cols), 1.])
    if dual.success:
        for tol in (0., 1e-12, 1e-9):
            support = np.where(dual.x > tol)[0].tolist()
            try:
                certificate(a, step, support)
            except ArithmeticError:
                continue
            return dict(exclusion=support)
    # Uniform interior slack with mean Q=1 gives a simple rational witness.
    fit = lp(np.r_[np.zeros(cols), -1.], A_eq=[np.r_[b[q].mean(0), 0.]], b_eq=[1.],
             A_ub=np.column_stack((-b, np.ones(rows))), b_ub=np.zeros(rows), bounds=(None,None))
    if fit.success:
        for digits in (6, 10, 16):
            values = [format(v, f".{digits}g") for v in fit.x[:-1]]
            if valid(a, step, list(map(F, values))):
                return dict(relaxed=values)
    return dict(unresolved=[dual.status, fit.status])


def controls(data):
    rng = np.random.default_rng(840775)
    wave = np.array([float(row[0]) for row in data])
    freq = 1/wave
    worst = np.zeros(2)
    for m in range(1, 5):
        for _ in range(64):
            eps = rng.uniform(1., 10.)
            f0, gamma, weight = [rng.uniform(lo, hi, (m,1))
                                 for lo,hi in ((.8,2.),(.001,1.),(.0005,2.))]
            diff = f0**2-freq**2
            index = np.sqrt(eps+np.sum(weight*f0**2/(diff-1j*gamma*freq), axis=0))
            target = np.array([wave*index.real*index.imag, index.real**2-index.imag**2])
            terms = diff**2+(gamma*freq)**2
            q = np.prod(terms, axis=0)
            numerator = np.array([q*0, q*eps])
            for j in range(m):
                residual = np.prod(np.delete(terms, j, axis=0), axis=0)
                scale = weight[j]*f0[j]**2*residual
                numerator[0] += .5*gamma[j]*scale
                numerator[1] += diff[j]*scale
            error = abs(numerator/q-target).max(1)/abs(target).max(1)
            if not np.all(error <= 1e-10):
                raise ValueError("Synthetic disagreement")
            worst = np.maximum(worst, error)
    return worst.tolist()


def cases(data):
    for label, sample in (("held", data[1::3]), ("train", [v for j,v in enumerate(data) if j%3!=1]),
                          ("all", data)):
        for rounded in (False, True):
            for both in (False, True):
                for m in range(1, 5):
                    yield label, sample, m, rounded, both


def run():
    import scipy
    data = source()
    records = []
    for name, sample, m, rounded, both in cases(data):
        result = decide(*constraints(sample, m, rounded, both))
        print(name, m, rounded, both, next(iter(result)), flush=True)
        records.append(result)
    return dict(pin=PIN, script=digest(__file__), controls=controls(data), results=records,
                scipy=scipy.__version__, numpy=np.__version__)


if __name__ == "__main__":
    content = json.dumps(run(), separators=(",",":"), allow_nan=False)
    with Path(sys.argv[1]).open("xb") as out:
        out.write(gzip.compress(content.encode(), mtime=0))
