import unittest

import numpy as np

from scripts import leak_mat01 as m


class WeakHarmonic(unittest.TestCase):
    def test_exact_fields_and_disjoint_windows(self):
        self.assertLessEqual(max(m.synthetic(m.poles())), 1e-10)

    def test_lone_lower_line_produces_the_whole_spurious_fixed_upper(self):
        t = np.arange(1283)/8
        lines = np.array([[.6428,.002],[.6732,-.0001]])
        source = np.exp(-lines[0,1]*t/2)*np.cos(2*np.pi*lines[0,0]*t)
        profile = np.random.default_rng(13).normal(size=(2,4,5,3))
        field = source[:,None,None,None,None]*profile
        w = np.ones((5,3))
        fixed = m.trial(field,w,60,None)[0][1]
        amplitudes,error,leak,_ = m.trial(field,w,60,lines)
        self.assertGreater(abs(fixed).max(), .01)
        self.assertLess(abs(amplitudes[1]).max(), 1e-12)
        self.assertLess(error.max(), 1e-12)
        np.testing.assert_allclose(fixed,leak,rtol=0,atol=1e-12)
        # A disturbance in 40..59.875 is excluded from the last training fit.
        field[320:480] *= 2
        repeat,errors,*_ = m.trial(field,w,60,lines)
        np.testing.assert_array_equal(repeat,amplitudes)
        np.testing.assert_allclose(errors[1],.5,rtol=0,atol=1e-12)
