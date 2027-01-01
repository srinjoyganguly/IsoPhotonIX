import unittest

from scripts import group_mat01 as g


class DispersionConsistency(unittest.TestCase):
    def test_derivative_extrapolates_cubic_dispersion_and_keeps_failure(self):
        h = .0002
        freq = [.64 + x*.375 + 2*x*x + 10*x**3 for x in (-2*h,-h,h,2*h)]
        d = {"raw":"mock", "code":g.f.sha(g.__file__), "freq":freq, "vg":.375,
             "full":.375, "original":.375, "target":.64, "centre":.64, "finite":.25}
        mode = {"raw":"mock", "full":.375, "ratio":2/3, "finite":.25, "passed":True}
        report = g.statistics(d,mode)
        self.assertAlmostEqual(report["slope"], .375, places=11)
        self.assertTrue(report["passed"])
        for key,scale in (("original",1.00002),("finite",.9999),("centre",1.000001)):
            altered = {**d, key:d[key]*scale}
            self.assertFalse(g.statistics(altered,mode)["passed"])
        self.assertFalse(g.statistics(d,{**mode, "passed":False})["passed"])
