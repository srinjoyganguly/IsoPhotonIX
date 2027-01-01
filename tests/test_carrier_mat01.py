import unittest

import numpy as np
from scripts import carrier_mat01 as m


class CarrierTransfer(unittest.TestCase):
    def test_separation(self):
        x = [(m.Q(1),m.Q(2))]*4
        self.assertFalse(m.separation(x)["violations"])
        y = x.copy()
        y[1] = (m.Q(3),m.Q(4))
        bad = m.separation(y)
        self.assertEqual([v[2] for v in bad["violations"]],["growth","decrease","decrease"])
        x[0] = (m.Q(-2),m.Q(-1))
        self.assertEqual(m.separation(x)["negative"],[810])

    def test_reported_and_engineering_intervals(self):
        out = m.spectral(m.load())
        target,reported = out["temperature"]
        self.assertFalse(reported["violations"])
        self.assertEqual(len(target["violations"]),1)
        low,high,test,v = target["violations"][0]
        self.assertEqual((low,high,test),(810,840,"decrease"))
        self.assertAlmostEqual(v,8.44392346)

    def test_relaxing_current(self):
        conductivity,chi = m.response(400.,2e-15)
        self.assertTrue(np.all(chi.imag>0))
        self.assertTrue(np.all(chi.real<0))
        np.testing.assert_allclose(chi.real/chi.imag,-m.OMEGA*2e-15)
        np.testing.assert_allclose(conductivity.real,m.EPS*m.OMEGA*chi.imag)
        self.assertTrue(np.all(np.diff(conductivity.real)>0))
        self.assertEqual(m.mixtures(),512)
