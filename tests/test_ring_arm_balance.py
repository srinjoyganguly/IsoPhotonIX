"""Check the signed power decomposition without any GPU dependency."""
import unittest

import numpy as np

from scripts.check_ring_arm_balance import fraction, split


class BalanceTests(unittest.TestCase):
    def test_signed_remainder_is_not_a_power_norm(self):
        from scripts.check_ring_subspace import known_wave, decompose, direction
        np.testing.assert_allclose(known_wave(), [-5., -4., -1.])
        mode = np.array([1., 0., 0., 2.])[:,None,None]
        basis, dual = direction.pair(mode, 1.)
        wave = (2j*basis[1] + np.array([0.,2.,-4.,0.])[:,None,None])[None]
        np.testing.assert_allclose(decompose(wave,basis,dual,1.), [[0.,-4.,4.]], atol=1e-14)
        with self.assertRaises(AssertionError):
            decompose(wave,basis,dual/2,1.)

    def test_cross_terms_and_core_partition(self):
        a = np.ones((4,2,1),complex)
        a[2] = 0.
        d = np.zeros_like(a)
        d[:,1,0] = 1j*np.array([1,2,3,4])
        row = split(a,a+d,np.array([[1.],[.25]]),1)
        np.testing.assert_allclose(row[:9],[-1,-1,0,0,-.25,2,-3,.75,.75])
        b = split(a,2*a,np.ones((2,1)),1)
        np.testing.assert_allclose(b,[3,1,1,1,1,1,0,0,0,.5])

    def test_partial_cell_area_and_empty_residual(self):
        for m in (24,28):
            x = np.arange(-20,21)+.17
            y = np.arange(-14,15)
            mask = np.outer(fraction(x,.4*m),fraction(y,.18*m))
            self.assertAlmostEqual(mask.sum()/m**2,.072)
            field = np.ones((4,*mask.shape))
            self.assertEqual(split(field,field,mask,m)[-3:],[None,None,0.])
