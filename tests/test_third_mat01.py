import unittest
import numpy as np

from scripts import third_mat01 as s


class ThreeLines(unittest.TestCase):
    def test_primary_and_growth(self):
        time = np.arange(1283)/8
        for side in (.001,-.001):
            lines = np.array([[.61,.003],[.64,.002],[.67,side]])
            fields = s.t.basis(time,lines)
            ids = (s.n.T*8).astype(int)
            # Each component gives an independent damped oscillator.
            powers = np.repeat([1.,.4,.8],2)
            v = fields[:,:6]*np.sqrt(powers)
            detector = np.full(42,.002/6)
            detector[[0,9]] = 1
            detector[[16,17,19,25,31,37]] *= 5
            gram = (v[ids]@v[ids].T)[:,:,None]*detector
            rows = np.c_[time,v[:,::2],np.sum(v*v,axis=1)[:,None]*detector]
            rates,info = s.estimate(rows,gram,20,lines)
            np.testing.assert_allclose(rates[:,0],.002,atol=1e-14,rtol=0)
            self.assertLess(info["early"].max(),1e-10)
            self.assertEqual(info["valid"],side>0)
