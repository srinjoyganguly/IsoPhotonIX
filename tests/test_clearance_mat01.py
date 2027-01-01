import unittest

import numpy as np

from scripts import review_clearance_mat01 as m


class SignedWindows(unittest.TestCase):
    def test_separate_normalisations_and_mirror(self):
        v = np.zeros((1283,46))
        v[:,0] = np.arange(1283)/8
        k = .003
        u = np.exp(-k*v[:,0])
        v[:,4],v[:,13] = u,2*u
        flux = k*u[:,None]
        v[:,5:7],v[:,14:16] = flux/2,flux
        v[:,11:13],v[:,20:22] = flux/4,flux/2
        for j in range(4):
            start = 22+6*j
            v[:,start:start+6] = flux*np.array([.25,.5,.125,-.125,.125,.125])
        self.assertLess(max(m.c.validate(v)),1e-12)
        rates,powers,errors,ok = m.integrals(v)
        self.assertTrue(ok)
        np.testing.assert_allclose(rates[:,:,1],k,atol=1e-14,rtol=0)
        np.testing.assert_allclose(powers[:,:,1],k/2,atol=1e-14,rtol=0)
        pilot = v[1:17].copy()
        pilot[:,0] -= 80
        m.c.check_pilot(pilot,pilot.copy())
        bad = pilot.copy()
        bad[1,24] *= -1
        with self.assertRaises(ArithmeticError):
            m.c.check_pilot(bad,bad.copy())
        with self.assertRaises(AssertionError):
            m.c.check_pilot(pilot,bad)
        v[0,28] *= -1
        with self.assertRaises(AssertionError):
            m.c.validate(v)

    def test_missing_receiver_penalised(self):
        original = np.ones((3,8))
        v = original.copy()
        args = np.ones((3,4,6)),np.ones(3),original
        self.assertTrue(m.offsets(v,*args)["passed"])
        v[2,6] = np.nan
        out = m.offsets(v,*args)
        self.assertFalse(out["passed"])
        self.assertEqual(out["expanded"],23)
        np.testing.assert_array_equal(out["agreements"],np.full((4,2),23))
