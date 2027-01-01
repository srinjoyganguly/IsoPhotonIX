import unittest

import numpy as np

from scripts import review_aperture_mat01 as m


class SignedOverlap(unittest.TestCase):
    def test_two_directions_and_remainder(self):
        mode = np.zeros((3,2,4,2,3))
        mode[:,:,0] = 2
        mode[:,:,3] = 3
        fields = np.ones((5,2,4,2,3))
        x = np.arange(5)
        fields[:,:,0] = 2*(x+1)[:,None,None,None]
        fields[:,:,3] = 3*(x-1)[:,None,None,None]
        result = m.overlaps(fields,mode,np.ones((2,3))/6)
        self.assertEqual(result.shape,(5,2,10))
        for i in range(5):
            expected = [6*(i*i-1)-1]+[6*(i*i-1)]*3+[6*i*i]*3+[6]*3
            for plane in result[i]:
                np.testing.assert_allclose(plane,expected,atol=1e-12,rtol=0)
        with self.assertRaises(ValueError):
            m.overlaps(fields,np.zeros_like(mode),np.ones((2,3)))

    def test_withheld_straight_pulse(self):
        q = np.ones((3,2,11))
        q[:,:,8:] = .005
        q[:,:,1:5] = .95
        self.assertTrue(m.controls(q)["passed"])
        q[2,0,1] = .82
        self.assertFalse(m.controls(q)["passed"])
        q[2,0,1] = .95
        q[1,1,8] = .02
        self.assertFalse(m.controls(q)["passed"])

    def test_missing_denominator(self):
        p = np.ones((3,8))
        p[1,2] = np.nan
        p[0,2] = -2
        result = m.decisions(np.ones((3,2,3)),p)
        self.assertEqual(result.shape,(3,6,8))
        np.testing.assert_array_equal(result.sum((0,2)), np.full(6,22))
