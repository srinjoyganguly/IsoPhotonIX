import unittest

import numpy as np
from scripts import parity_mat01 as p


class LeadControls(unittest.TestCase):
    def test_reflection_power(self):
        base = np.arange(60.).reshape(2,2,5,3)
        same = base+base[...,::-1,:]
        other = base-base[...,::-1,:]
        v = np.stack([same+other,2*same,3*other,3*same+4*other],axis=-3)
        weights = np.ones((5,3))
        powers,defect = p.symmetry(v,weights)
        np.testing.assert_allclose(defect,0.,atol=1e-14)
        np.testing.assert_allclose(powers[:,0],(3*same**2).sum((-1,-2)))
        expected = (4*other**2).sum((-1,-2))
        # The even Ez and odd Hy belong to different sectors.
        np.testing.assert_allclose(powers[:,1],expected)

    def test_two_frequencies_and_phase(self):
        t = np.arange(801)/8+60
        rng = np.random.default_rng(781)
        values = rng.normal(size=(5,2,4,3,2))
        field = np.einsum("ij,j...->i...",p.design(t),values)
        w = np.ones((3,2))
        waves,residual = p.harmonic(t,field,w)
        np.testing.assert_allclose(waves,p.split(values[1::2]+1j*values[2::2]),atol=1e-12)
        self.assertLess(residual.max(),1e-7)
        m = waves[0,0,0]
        step = 2*np.pi*.25*.64*2.3
        def test(extra):
            pair = np.array([m,3*m*np.exp(1j*(step+extra))])
            return p.shape(pair,m,[2.3,0,.64],w)
        self.assertTrue(p.fits(test(.049)))
        self.assertFalse(p.fits(test(-.051)))
        np.testing.assert_allclose(test(-.051)[2],[-.051,-.051],atol=1e-14)

    def test_modes_and_control(self):
        rows = np.zeros((3,2,3,7))
        rows[...,0] = 1.6
        rows[...,1] = 1.
        rows[...,2] = p.l.FREQ
        rows[...,4] = 1.
        cases = [dict(rows=rows),dict(rows=rows.copy())]
        self.assertTrue(p.guided(cases)["passed"].all())
        cases[1]["rows"][2,1,2,0] = 1.606
        self.assertEqual(p.guided(cases)["passed"].sum(),5)
