"""Bound both indirect-emission conventions and replay the chapter's literature checks."""
from decimal import Decimal as D, localcontext
import gzip
from hashlib import sha256
import io
from itertools import product
import json
from math import expm1, pi
from pathlib import Path
import sys
from zipfile import ZipFile

from scripts.check_silicon_intersections import DOC, ROOT, checked

AMENDMENT = "5d50379ca5e130f2cc137ef6d4422abae1208dc629639c5d69dab5f1d12ea3e5"
TABLE = "4c0052237dc530e80e36ad36ceae170fd790656d2845dd0010022b231ca7f9a7"
EV_NM = 6.62607015e-34 * 299792458 / 1.602176634e-28
KT = 8.617e-5 * 295


def direct(nm, p, sign):
    """Independent SI audit in a 60-digit decimal context, returning inverse cm."""
    a, b, u, c, v, beta, g = p
    energy = D("6.62607015e-34") * 299792458 / (D("1.602176634e-28") * nm)
    result = D(0)
    for w, x, y in ((u, a, b), (v, D(0), c)):
        z = (-w / (D("8.617e-5") * 295)).exp()
        for delta, weight in ((w, z), (-w, 1 + (sign-1) * z)):
            e = max(D(0), energy + delta - g)
            result += (x * e.sqrt() + y * e**beta) * weight / (1-z)
    return float(result)


def bounds(nm, p, sign):
    """Enclose alpha in inverse cm. Every positive detuning must be below 1 eV."""
    a, b, u, c, v, beta, gap = p
    limits = [0., 0.]
    for w, x, y in ((u, a, b), (v, (0., 0.), c)):
        population = [1/expm1(t/KT) for t in w]
        for side in (-1, 1):
            scale = population if side == 1 else [1 + sign*N for N in population]
            energies = [max(0., EV_NM/nm - g + side*t) for g, t in product(gap, w)]
            if max(energies) >= 1:
                raise ValueError("Unsupported detuning")
            shape = [x[i]*e**.5 + y[i]*e**beta[1-i]
                     for i, e in enumerate((min(energies), max(energies)))]
            values = [s*h for s, h in product(scale, shape)]
            limits[0] += min(values)
            limits[1] += max(values)
    return limits


def tables(base, spec):
    old = checked(base/"mat01/schinke14.txt", TABLE)
    archive = checked(base/"independent-silicon-observations/isfh-alpha.zip", spec["isfh"])
    with ZipFile(io.BytesIO(archive)) as z:
        new = z.read("alphaSi_data.txt").decode("latin1").split("lambda [nm]")[1]
    for start, rows in ((950, old.decode()), (700, new)):
        table = {}
        for row in rows.splitlines():
            parts = row.split()
            if len(parts) == 3 and parts[0].isdigit():
                nm = int(parts[0])
                if nm in range(start, 1201, 10):
                    if nm in table:
                        raise ValueError("Repeated wavelength")
                    table[nm] = (float(parts[1]), float(parts[2])/100)
        if list(table) != list(range(start, 1201, 10)):
            raise ValueError("Wrong wavelength grid")
        yield table


def assess(base):
    spec = json.loads(checked(DOC/"emission-mat01-amendment.json", AMENDMENT))
    plan = json.loads(checked(DOC/"emission-mat01-protocol.json", spec["plan"]))
    raw = checked(base/"si30/indirect/parameters.txt", plan["parameters"])
    pairs = [tuple(map(D, s.split())) for s in raw.decode().splitlines()]
    p = [centre for centre, _ in pairs]
    points = [(float(v),)*2 for v in p]
    box = [(float(v-r), float(v+r)) for v, r in pairs]
    final_nm = EV_NM/(box[6][0]-box[2][1])
    out = dict(cutoff_bound_nm=final_nm, plan=AMENDMENT, generator=sha256(Path(__file__).read_bytes()).hexdigest(),
               table=TABLE, threshold_K=[float(q/(D("8.617e-5")*D(2).ln()))
                                         for q in (p[4]-pairs[4][1], p[4], p[4]+pairs[4][1])])
    worst = 0.
    for year, data in zip(("2014", "2015"), tables(base, spec), strict=True):
        for sign in (-1, 1):
            tests = dict(two=[], absolute=[], relative=[], overlap=[], zero=[])
            errors, gaps = [], []
            for nm, (alpha, u) in data.items():
                pred = direct(nm, p, sign)
                lo, hi = bounds(nm, box, sign)
                worst = max(worst, abs(bounds(nm, points, sign)[0]-pred))
                if not lo-1e-10 <= pred <= hi+1e-10 or pred < 0:
                    raise ArithmeticError("Invalid enclosure or total")
                error = pred/alpha - 1
                k = alpha*nm/(4e7*pi)
                errors.append(round(error, 8))
                if 950 <= nm <= 1000:
                    gaps.append(1 - (hi+1e-10)/(alpha*(1-u)))
                tests["two"].append(abs(error) <= .02)
                tests["absolute"].append(abs(error)*k <= .0005)
                tests["relative"].append(abs(error) <= .15 if k > .0001 else None)
                tests["overlap"].append(lo-1e-10 <= alpha*(1+u) and hi+1e-10 >= alpha*(1-u))
                tests["zero"].append(pred == 0)
            out[year+("+" if sign == 1 else "-")] = dict(
                start_nm=min(data), errors=errors, min_gap=min(gaps), **{
                    name: "".join("." if v is None else "+" if v else "-" for v in row)
                    for name, row in tests.items()})
    if worst > 1e-10:
        raise ArithmeticError("Independent absorption calculation differs")
    return dict(out, audit_cm_inverse=worst)


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 60
        result = assess(ROOT/"datasets")
    with Path(sys.argv[1]).open("xb") as output:
        output.write(gzip.compress(json.dumps(result, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
