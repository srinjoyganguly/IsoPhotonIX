"""Score frozen silicon forecasts at 300 K using a local Green and Keevers Table I transcript."""
import argparse
import csv
from decimal import Decimal as D, localcontext, ROUND_CEILING
from fractions import Fraction as Q
from hashlib import sha256
import json
import math
from pathlib import Path

from scripts import transmission_si30 as fixed

ABS, REL, FLOOR = D(".0005"), D(".15"), D(".0001")
POWER = "bd51f0a134cd5b1650073bb2b17c2492e8c18d134e055d5ea367a3485bce733e"
FREEZE = "17af4b6baff9484000910370be894d2f1d26afcb01a4c4d5499ec40bddab7870"
TARGET = "b76e6900a1c9386f073d93e1a0ee778abbe9ea83b2d9a76d136c1e2710204be3"


def half(d):
    return D(10)**d.as_tuple().exponent/2


def observations(rows):
    target, inconsistent = {}, []
    for row in csv.DictReader(rows.decode("ascii").splitlines()):
        nm = int(row["nm"])
        a, printed = D(row["alpha_cm_inverse"]), D(row["k"])
        if not a.is_finite() or not printed.is_finite() or a <= 0 or printed <= 0 or nm in target:
            raise ValueError("Invalid optical observation")
        scale = D(nm)/(40000000*fixed.PI)
        centre, rounding = scale*a, scale*half(a)
        if not math.isclose(2*math.tau*float(centre)/(nm*1e-9), float(a)*100, rel_tol=1e-13):
            raise ArithmeticError("Inconsistent absorption units")
        if abs(centre-printed) > rounding+half(printed):
            inconsistent.append(nm)
        target[nm] = centre, centre*D(".04"), rounding
    if list(target) != list(fixed.NM):
        raise ValueError("Unexpected optical grid")
    return target, inconsistent


def gate(nm, p, t, dp=0, dt=0, *, some=False):
    """Use farthest endpoints for all values and closest points for possible agreement.

    p and t denote prediction and target. Above the floor both admissible prediction
    limits increase with target. Overlapping bands admit exact equality.
    """
    if min(dp, dt) < 0 or min(p-dp, t-dt) <= FLOOR:
        raise ValueError("Invalid range or extinction floor reached")
    if some:
        difference = max(0, abs(p-t)-dp-dt)
        tests = difference <= ABS, difference <= REL*(t+dt if p > t else t-dt)
    else:
        errors = [(abs(p+dp-t+dt), t-dt), (abs(t+dt-p+dp), t+dt)]
        tests = tuple(all(e <= lim(x) for e, x in errors) for lim in (lambda _: ABS, lambda x: REL*x))
    # Independent SI-unit check. Reconstruct intensity decay and intersect
    # the allowed predictions by two linear inequalities per endpoint.
    # Rational inequalities after unit conversion retain equality at both limits.
    scale = Q(2*math.tau)*10**9/nm
    low, high = [Q(x)*scale for x in (p-dp, p+dp)]
    a, b = [Q(x)*scale for x in ((t-dt, t+dt) if some else (t+dt, t-dt))]
    left, right = (high, low) if some else (low, high)
    audit = left >= a-scale/2000 and right <= b+scale/2000, 20*left >= 17*a and 20*right <= 23*b
    if audit != tests:
        raise ArithmeticError("Independent intensity attenuation check disagrees")
    return tests


def classify(nm, source, target):
    p = source[0]
    t, dt, rt = target
    a, r = gate(nm, p, t)
    row = dict(absolute=a, relative=r, central=a and r, endpoints=all(gate(nm, p, t, 0, dt)))
    if len(source) > 1:
        _, dp, rp = source
        row.update(full=all(gate(nm, p, t, dp, dt)), overlap=abs(p-t) <= dp+dt,
                   rounding=all(gate(nm, p, t, rp, rt, some=True)))
    return row


def summary(table, obs):
    flags = {nm: classify(nm, row, obs[nm]) for nm, row in table.items()}
    diff = {nm: abs(row[0]-obs[nm][0]) for nm, row in table.items()}
    maximum = float(max(diff.values()))
    relative = float(max(v/obs[nm][0] for nm, v in diff.items()))
    return dict(nm=list(table), max_abs=round(maximum, 7), max_rel=round(relative, 5),
                passes={key: [nm for nm, row in flags.items() if row[key]] for key in next(iter(flags.values()))})


def maximum(p, t):
    """Supremum of |exp(-p*x) - exp(-t*x)| for x = 4 pi length / wavelength."""
    a, b = sorted((p, t))
    if a <= 0:
        raise ValueError("Need positive extinction")
    if a == b:
        return D(0)
    x = (b/a).ln()/(b-a)
    return (-a*x).exp()-(-b*x).exp()


def verify_maximum(nm, p, t):
    # Field propagation in metres, with an arbitrary common real index.
    import cmath
    k0 = math.tau/(nm*1e-9)
    def power(z):
        return abs(abs(cmath.exp(1j*k0*z*complex(3.7, float(p))))**2 -
                   abs(cmath.exp(1j*k0*z*complex(3.7, float(t))))**2)
    left, right = 0., 40/(2*k0*float(min(p, t)))
    for _ in range(100):
        a, b = (2*left+right)/3, (left+2*right)/3
        if power(a) > power(b):
            right = b
        else:
            left = a
    exact = maximum(p, t)
    return exact, abs(float(exact)-power((left+right)/2))


def assess(base):
    with localcontext() as ctx:
        ctx.prec = 42
        return _assess(base)


def _assess(base):
    checked = fixed.prior.checked
    freeze = json.loads(checked(fixed.DOC/"transmission-si30-freeze.json", FREEZE))
    checked(Path(fixed.__file__), freeze["generator"])
    checked(fixed.DOC/"transmission-si30-power.json", POWER)
    models, historical = fixed.forecast(base)
    if freeze["forecasts"] != fixed.digest(models) or freeze["dependent"] != fixed.digest(historical):
        raise ValueError("Forecast or comparator changed")
    target, flagged = observations(checked(base/"si30/gk95.csv", TARGET))
    both, checks = {}, []
    for key in ("J_fit", "S_fit"):
        both[key] = {}
        for nm in fixed.NM[6:]:
            hit = models[key][nm]
            sources = [target[nm], models["W"][nm]]
            records = [classify(nm, hit, src) for src in sources]
            both[key][nm] = {metric: all(record[metric] for record in records) for metric in ("central", "endpoints")}
            worst = max(abs(hit[0]-v)+err for v, err, _ in sources)
            both[key][nm]["max_endpoint_error"] = round(float(worst), 7)
            errors = []
            for family, rows in (("transmission", sources), ("all_four", [models["J"][nm], models["S"][nm]])):
                for value, width, _ in rows:
                    for endpoint in (value-width, value+width):
                        err, numerical = verify_maximum(nm, hit[0], endpoint)
                        errors.append(err)
                        checks.append(numerical)
                both[key][nm][family+"_power"] = float(max(errors).quantize(D(".00001"), rounding=ROUND_CEILING))
    return dict(power=POWER, checked_maxima=len(checks), power_check_passed=max(checks) <= 1e-12,
                freeze=FREEZE, script=sha256(Path(__file__).read_bytes()).hexdigest(), transcript=TARGET,
                rounding_conflicts=flagged, internally_consistent=not flagged,
                dependent_2008_matches_at_print_precision=[
                    nm for nm, v in historical.items() if abs(v-target[nm][0]) <= target[nm][2]+half(v)],
                by_source={k: summary(v, target) for k, v in models.items()}, both_transmission_series=both)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=fixed.prior.ROOT/"datasets")
    args = parser.parse_args()
    data = assess(args.base)
    with args.output.open("x") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    for key, row in data["by_source"].items():
        print(key, row["max_abs"], row["max_rel"], {k: len(v) for k, v in row["passes"].items()})
    print(data["both_transmission_series"], data["rounding_conflicts"])
