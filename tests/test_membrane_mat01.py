import unittest

import numpy as np

from scripts import membrane_mat01 as m


class ThermalSlab(unittest.TestCase):
    def test_known_thickness_is_not_excluded(self):
        t = np.array([310.,440.])
        n = np.array([4.3+.05j,4.45+.08j])
        signal = m.power(n,.34)
        for w in (.47,.5):
            result = m.cover(t,signal,n,w,.025)
            self.assertFalse(result["passed"])
            self.assertLess(result["witness"][2],.025)

    def test_finite_differences_and_phase_extrema(self):
        n = np.array([4.33+.06j,4.44+.081j])
        d = np.linspace(.01,2,400)[:,None]
        h = 1e-6
        slope = abs(m.power(n,d+h)-m.power(n,d-h))/(2*h)
        upper,bound = m.limits(n,d-h)
        self.assertTrue(np.all(slope<=bound))
        self.assertTrue(np.all(m.power(n,d)<=upper))
        lo,hi = m.phase(np.array([-4.,-1.,1.]),np.array([4.,1.,4.]))
        np.testing.assert_allclose(lo,[-1.,np.cos(1.),-1.],atol=1e-13)
        np.testing.assert_allclose(hi,[1.,1.,np.cos(1.)],atol=1e-13)
