"""Replay silicon exclusion certificates in unscaled physical coordinates."""
from fractions import Fraction as F
import gzip
import json
from pathlib import Path

from scripts import shape_mat01 as probe

PIN = "5368a8f47a77ea8bdf03863a70f37def7afa9632320f2eed33004bdc5f947ee1"


def physical(row, rounded):
    wavelength, n, k = row
    # Reconstruct each corner directly from milli-units in the public table.
    if any((v*1000).denominator != 1 for v in row):
        raise ValueError("Unexpected precision")
    x = F(1, 1)/wavelength**2
    values = []
    for sign_n in (-1, 1):
        for sign_k in (-1, 1):
            real = F(n*2000+sign_n*(20+rounded), 2000)
            imag = F(k*2000+sign_k*(1+rounded), 2000)
            values.append((wavelength*real*imag, (real+imag)*(real-imag)))
    first, second = map(sorted, zip(*values))
    return x, (first[0], first[-1], second[0], second[-1])


def test_poles(x, order):
    # Direct rational evaluation on a nontrivial set of damped poles.
    den, loss, dielectric = F(1), F(0), F(5)
    for j in range(1, order+1):
        f0, gamma, strength = F(6+j, 6), F(j, 17), F(1, j)
        a = f0*f0-x
        b = a*a+gamma*gamma*x
        den *= b
        loss += strength*f0*f0*gamma/(2*b)
        dielectric += strength*f0*f0*a/b
    return den, loss, dielectric


def audit(sample, order, rounded, both, multipliers):
    size = 5 if both else 3
    if not multipliers or any(not 0 <= j < len(sample)*size or type(w) != int or w <= 0
                              for j,w in multipliers.items()):
        raise ValueError("Expected positive integer weights")
    terms, strict, direct = [], 0, F(0)
    for i, row in enumerate(sample):
        x, (a,b,c,d) = physical(row, rounded)
        z, l, u, r, s = (multipliers.get(i*size+j, 0) if j < size else 0 for j in range(5))
        strict += z
        # Each of the three polynomials is free in its own monomial basis.
        terms.append((x, z-a*l+b*u-c*r+d*s, l-u, r-s))
        q,h,e = test_poles(x, order)
        direct += q*(z+l*(h-a)+u*(b-h)+r*(e-c)+s*(d-e))
    if strict <= 0 or direct:
        raise ValueError("Direct pole or strict-weight check")
    for j, degree in enumerate((2*order, 2*order-2, 2*order), 1):
        for power in range(degree+1):
            if sum(row[0]**power*row[j] for row in terms):
                raise ValueError("Unbalanced moment")
    return sorted({int(1000*sample[j//size][0]) for j in multipliers})


def relaxed(sample, m, rounding, both, values):
    size = 2*m+1
    if len(values) != (3 if both else 2)*size-2:
        raise ValueError("Dimensions")
    rational = list(map(F, values))
    for row in sample:
        x, (a,b,c,d) = physical(row, rounding)
        def evaluate(coeff):
            y = F(0)
            for v in reversed(coeff):
                y = y*(4*x-F(13,2))+v
            return y
        q = evaluate(rational[:size])
        if q <= 0 or not a <= evaluate(rational[size:size*2-2])/(1000*q) <= b:
            raise ValueError("Relaxed loss")
        if both and not c <= F(27,2)+evaluate(rational[size*2-2:])/q <= d:
            raise ValueError("Relaxed dispersion")


def run():
    file = probe.DOC/"shape-mat01.json.gz"
    if probe.digest(file) != PIN:
        raise ValueError("Evidence changed")
    data = json.loads(gzip.decompress(file.read_bytes()))
    if data["pin"] != probe.PIN or data["script"] != probe.digest(probe.__file__):
        raise ValueError("Different script")
    rows = probe.source()
    counts = dict(excluded=0, relaxed=0, lifted=0)
    previous = {}
    for (name, sample, m, rounded, both), rec in zip(probe.cases(rows), data["results"], strict=True):
        if "exclusion" in rec:
            a, step = probe.constraints(sample, m, rounded, both)
            weights = probe.certificate(a, step, rec["exclusion"])
            wavelengths = audit(sample, m, rounded, both, weights)
            counts["excluded"] += 1
            print(name, m, int(rounded), int(both), wavelengths)
        else:
            key = name, m, rounded, both
            if "unresolved" in rec:
                # The original two numerical searches remain unresolved. The exact
                # witness one order lower is still a witness with zero high powers.
                if not (name == "held" and m == 4 and both):
                    raise ValueError("Unknown failure")
                old = previous[(name, m-1, rounded, both)]
                n = 2*m-1
                pad = ["0", "0"]
                values = old[:n]+pad+old[n:2*n-2]+pad+old[2*n-2:]+pad
                counts["lifted"] += 1
            else:
                values = rec["relaxed"]
                counts["relaxed"] += 1
            relaxed(sample, m, rounded, both, values)
            previous[key] = values
    return counts


if __name__ == "__main__":
    print(run())
