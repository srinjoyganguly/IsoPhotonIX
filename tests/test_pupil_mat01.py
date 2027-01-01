import importlib.util
import unittest

import numpy as np

from scripts import review_pupil_mat01 as review

s,p = review.s, review.p


class Collection(unittest.TestCase):
    def test_vacuum_and_uniform_absorber(self):
        for index in (1., 3.8+.032j):
            field,reciprocal,energy = p.layer(lambda t:index+0*t,0.,.5,40,True)
            np.testing.assert_allclose(field,(p.J==0)*p.w.film(index)[1],rtol=0,atol=1e-12)
            self.assertLess(reciprocal,1e-12)
            self.assertLess(max(energy),1e-12)

    def test_coherent_stop_phase_and_time_integral(self):
        kernel = s.kernel(.5,.45)[0]
        phase = np.exp(2j*np.pi*.25*p.J)
        form = (phase[:,None]*phase[None,:].conj()*kernel)[None]
        u = np.linspace(0,1,65)
        field = np.zeros((len(u),len(p.J)),complex)
        field[:,38],field[:,39] = .7,-.1j*u
        power = s.power(form,field)
        k = np.asarray(s.p.prev.K)
        expected = (.49*kernel[38,38]+.14*kernel[38,39]*p.g.means(k,1).T+
                    .01*kernel[39,39]*p.g.means(k,2).T)
        for value in power[0]:
            np.testing.assert_allclose(value,expected,rtol=0,atol=1e-13)

    def test_negative_calibration_remains_failed(self):
        values = np.arange(12,dtype=float)[None]
        curves,valid,errors = s.profiles(values,np.ones((3,2,9)))
        self.assertFalse(valid[0])
        self.assertTrue(np.isnan(curves).all() and np.isnan(errors).all())

    def test_no_mimic_without_specular_leakage(self):
        kernel = np.zeros((3,1,3,len(p.J),len(p.J)))
        kernel[...,39,39] = 1.
        old = np.stack([p.g.profiles(row) for row in p.g.means(np.asarray(p.prev.K),2).T])
        observation = np.broadcast_to(old[0], (3,2,9))
        samples = []
        for n in (64,128):
            field = np.zeros((n+1,len(p.J)),complex)
            field[:,39] = np.linspace(0,1,n+1)
            reference = [[[0,0]]+[[float(a.real)*(1-p.w.Q**2)**.25,0] for a in field[:,39]], [old]]
            samples.append(review.one(field,reference,kernel,observation))
        result = review.compare(samples,[],np.zeros((2,2)),np.zeros((2,2)))
        np.testing.assert_array_equal(result["counts"],0)
        np.testing.assert_array_equal(result["compared"],1)
        self.assertTrue(result["verified"].all())

    @unittest.skipUnless(importlib.util.find_spec("scipy"),"SciPy required for independent CDF")
    def test_circular_stop_products(self):
        for w,r in ((.5,.45),(4.,.1)):
            polar = s.kernel(w,r)
            np.testing.assert_allclose(polar,s.kernel(w,r,True),rtol=0,atol=1e-9)
            np.testing.assert_allclose(polar[1],s.scalar(w,r),rtol=0,atol=1e-9)
