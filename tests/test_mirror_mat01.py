import unittest

import numpy as np

from scripts import mirror_mat01 as m


class Mirror(unittest.TestCase):
    def test_matched_half_wave_and_transparent_control(self):
        z = np.array([1.4])
        n = np.array([1.])
        r,t = m.propagation(z,m.W/(2*z),1.,1.)
        np.testing.assert_allclose([r,t],[0.,-1.],rtol=0,atol=1e-13)
        waves,heat = m.match(n,np.array([m.W]),1.,1.)
        np.testing.assert_allclose(waves,[0.,1.],rtol=0,atol=1e-13)
        self.assertEqual(heat[0],0.)

    def test_lossless_analytic_stack_and_magnetic_sign(self):
        n,d,a,b = m.stack(2,False,0)
        y = b*(n[0].real/n[1].real)**4
        wave = m.propagation(n.real,d,a,b)
        self.assertAlmostEqual(wave[0], (a-y)/(a+y), places=13)
        for tm in (False,True):
            x,p = m.native(n.real,d,a,b,tm)
            np.testing.assert_allclose(x,wave,atol=1e-12,rtol=0)
            np.testing.assert_allclose(p,m.power(wave,a,b),atol=1e-12,rtol=0)

    def test_reverse_ports_and_layers_preserve_transmission_only(self):
        forward,reverse = [m.score(*m.stack(3,True,i),False)[0] for i in (0,3)]
        self.assertAlmostEqual(forward[1],reverse[1],places=13)
        self.assertGreater(abs(forward[0]-reverse[0]),1e-8)
        self.assertAlmostEqual(sum(forward[3:]),forward[2],places=13)

    def test_bounds_cover_independent_printing_perturbations(self):
        rng = np.random.default_rng(341)
        for j,(lo,hi,tmin,tmax) in enumerate(m.enclosure(),1):
            n,d,a,b = m.stack(j,True,0)
            n += rng.choice([-1,1],len(n))*.005
            n += 1j*rng.choice([-1,1],len(n))*np.tile([.05e-6,.005e-6],j)
            d += rng.choice([-.5,.5],len(n))
            b += rng.choice([-.005,.005])
            r,t,_ = m.power(m.propagation(n,d,a,b),a,b)
            self.assertTrue(float(lo)<=r<=float(hi))
            self.assertTrue(float(tmin)<=t<=float(tmax))
