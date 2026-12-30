import unittest
import numpy as np

from scripts.review_weaksource30 import overlap,effects


class Source(unittest.TestCase):
    def test_power(self):
        a=np.array([1.,0,0,1])
        b=np.array([0.,1,-1,0])
        q,_,_=overlap((a+2j*b)*(1+3j),-1j*a,1)
        self.assertAlmostEqual(q,.2)
        with self.assertRaises(ValueError):
            overlap(a,b*[1,1,-1,-1],1)

    def test_effects(self):
        q=np.array([[.9,.95],[.91,.97]])
        self.assertEqual(effects(q,True)["dominant"],"MPB")
        self.assertEqual(effects(q.T,True)["dominant"],"mesh")
        self.assertIsNone(effects(q,False)["dominant"])
        self.assertIsNone(effects(q[::-1,::-1],True)["dominant"])

    def test_aperture(self):
        from scripts.review_weakcut30 import power
        x=np.ones((4,161,161),complex)
        x[1:3]=0
        self.assertAlmostEqual(power(x[:,30:-30,30:-30])/power(x),(5/8)**2)
        x[3]*=-1
        self.assertLess(power(x),0)

    def test_periodic_midpoints(self):
        from scripts.measure_weakpitch30 import error
        x=np.random.default_rng(48).normal(size=(2,4,34))
        x[...,1::2]=(x[...,::2]+np.roll(x[...,::2],-1,axis=-1))/2
        np.testing.assert_array_equal(error(x),0.)
        x[1,2,-1]+=.01
        self.assertGreater(error(x)[1],1e-8)
