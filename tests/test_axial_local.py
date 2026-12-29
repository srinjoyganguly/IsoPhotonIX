import unittest
import numpy as np
from scripts.check_axial_local import profile


class Local(unittest.TestCase):
    def test_scalar_and_orthogonal(self):
        x=np.ones((3,1,2,2,1,1))
        def check(y):
            return profile(x,y,np.ones((1,1)),np.array([2j]))
        self.assertEqual(check(2j*x)["minimum"][0],0)
        y=2j*x
        y[:,:,:,0]*=-1
        out=check(y)
        self.assertAlmostEqual(out["minimum"][0],1)
        self.assertAlmostEqual(out["guide"][0],np.sqrt(2))

    def test_relative_balance_and_drift(self):
        x=np.ones((3,1,2,2,1,1))
        x[:,:,1]*=100
        y=x.copy()
        y[:,:,0]*=-1
        y[0]*=1.02
        out=profile(x,y,np.ones((1,1)),np.array([1]))
        self.assertAlmostEqual(out["minimum"][0],1)
        self.assertAlmostEqual(out["drift"][0][0],0)
        self.assertAlmostEqual(out["drift"][1][0],.02)
