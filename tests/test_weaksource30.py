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
