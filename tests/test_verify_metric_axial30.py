import unittest
import numpy as np

from scripts.verify_metric_axial30 import guide, area, compare, masked


class DirectGuide(unittest.TestCase):
    def test_signed_reverse(self):
        a=area(np.array([0.,.2,1]),np.array([0.,.4,1]),True)
        e,h=np.eye(3)[1:, :, None, None]
        phase=np.exp(.7j)
        for sign,expected in ((1,0),(-1,2j)):
            f=2j*phase*np.vstack([e,sign*h])
            self.assertAlmostEqual(guide(f,(e,h),a,.5,phase),expected)

    def test_wrap_and_missing(self):
        def values(t):
            return ([np.exp(1j*np.array([t]))]*2,)
        row=compare(values(3),values(-3),np.array([.2]),None,None)["direct"]
        self.assertAlmostEqual(row["forecast_residual_rad"][0],2*np.pi-6.2)
        with self.assertRaises(AssertionError):
            masked(np.array([0.]),np.array([False]),[0.])
