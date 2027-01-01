"""Independently reconstruct silicon exclusions via integer determinants."""
from contextlib import redirect_stdout
from fractions import Fraction
import gzip
import io
import json
import math
import unittest

from scripts import audit_shape_mat01 as audit

probe = audit.probe


def determinant(rows):
    # Exact fraction-free elimination, with row exchanges.
    a = [list(row) for row in rows]
    n = len(a)
    sign = previous = 1
    for k in range(n-1):
        pivot = next((i for i in range(k, n) if a[i][k]), None)
        if pivot is None:
            return 0
        if pivot != k:
            a[k], a[pivot] = a[pivot], a[k]
            sign = -sign
        for i in range(k+1, n):
            for j in range(k+1, n):
                value, residue = divmod(a[k][k]*a[i][j]-a[i][k]*a[k][j], previous)
                if residue:
                    raise ArithmeticError("Nonintegral determinant")
                a[i][j] = value
        previous = a[k][k]
    return a[-1][-1]*sign


def integer_rows(sample, support, order, rounded, stride):
    # Work in integer nm and thousandths of n and k, in the original x=f^2.
    d = 2*order
    rows, scales = [], []
    scale = 4*10**9
    for entry in support:
        i, kind = divmod(entry, stride)
        w, n, k = (int(x*1000) for x in sample[i])
        if kind == 0:
            q, h = scale, 0
        elif kind in (1, 2):
            side = 1 if kind == 2 else -1
            q = side*w*(2*n+side*(20+rounded))*(2*k+side*(1+rounded))
            h = -side*scale
        else:
            raise ValueError("Not a loss-only support")
        powers = [1000**(2*p)*w**(2*(d-p)) for p in range(d+1)]
        row = [q*v for v in powers]+[h*v for v in powers[:-2]]
        shared = math.gcd(*row)
        rows.append([v//shared for v in row])
        scales.append(Fraction(scale*w**(2*d), shared))
    return rows, scales


class SiliconShape(unittest.TestCase):
    def test_all_silicon_certificates_and_relaxed_witnesses(self):
        with redirect_stdout(io.StringIO()):
            checks = audit.run()
        self.assertEqual(checks, dict(excluded=22, relaxed=24, lifted=2))

    def test_independent_signed_minors(self):
        records = json.loads(gzip.decompress((probe.DOC/"shape-mat01.json.gz").read_bytes()))
        count = 0
        for case, record in zip(probe.cases(probe.source()), records["results"], strict=True):
            if "exclusion" not in record:
                continue
            name, sample, order, rounded, both = case
            with self.subTest(name=name, order=order, rounding=rounded, both=both):
                a, stride = probe.constraints(sample, order, rounded, both)
                support = record["exclusion"]
                self.assertEqual(len(support), 4*order+1)
                matrix, factors = integer_rows(sample, support, order, rounded, stride)
                minors = [(-1)**i*determinant(matrix[:i]+matrix[i+1:]) for i in range(len(matrix))]
                self.assertTrue(all(v*minors[0] > 0 for v in minors))
                self.assertTrue(any(i%stride == 0 for i in support))
                weights = probe.certificate(a, stride, support)
                ratios = {minor*factor/weights[i] for i,minor,factor in zip(support, minors, factors)}
                self.assertEqual(len(ratios), 1)
                count += 1
        self.assertEqual(count, 22)

    def test_loss_numerator_must_not_gain_denominator_terms(self):
        # A shifted loss numerator had given a false certificate in an initial local run.
        sample = probe.source()[1::3]
        a, step = probe.constraints(sample, 1, False, False)
        shifted = a.copy()
        for i in range(0, len(a), step):
            shifted[i+1] += 20*a[i]
            shifted[i+2] -= 20*a[i]
        weights = probe.certificate(shifted, step, [0, 4, 12, 17, 18])
        with self.assertRaises(ValueError):
            audit.audit(sample, 1, False, False, weights)

    def test_independent_known_oscillators(self):
        errors = probe.controls(probe.source())
        self.assertLessEqual(max(errors), 1e-10)
