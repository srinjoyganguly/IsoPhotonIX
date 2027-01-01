import importlib.util
import unittest

import numpy as np

from scripts import circuit01 as y, review_circuit01 as review


class Propagation(unittest.TestCase):
    def test_interfaces(self):
        for w in y.WIDTHS:
            edges,z,eps = y.geometry(w,True,40,[7,4],.25)
            np.testing.assert_array_equal(edges,-edges[::-1])
            area = np.outer(np.diff(edges),np.diff(z))
            self.assertAlmostEqual(float(area[eps==3.48**2].sum()),.5*w,places=13)
            self.assertIn(.312-w/2,edges)
        with self.assertRaises(ValueError):
            y.mirror([0,1],4)

    @unittest.skipUnless(importlib.util.find_spec("scipy"),"Requires SciPy")
    def test_fixed(self):
        arg = [.5,1.55,True,6,[4,3],0]
        g = y.geometry(.5,True,6,[4,3],0)
        n,fields = y.fixed(*g,1.55,2)
        self.assertGreater(n[0],n[1])
        for i,e in enumerate(fields):
            self.assertTrue(review.field(e,g[:2],arg,n[i],i)[0])
            self.assertFalse(review.field(e,g[:2],arg,n[i],1-i)[0])
            self.assertFalse(review.field(e,g[:2],arg,n[i]*1.01,i)[0])

    @unittest.skipUnless(importlib.util.find_spec("scipy"),"Requires SciPy")
    def test_pec(self):
        g = y.geometry(None,False,12,[.6,1.2],0)
        n,e = y.fixed(*g,1.55,1)
        ok,m = review.field(e[0],g[:2],[None,1.55,False,12,[.6,1.2],0],n[0],0)
        self.assertLess(m["discrete"],1e-10)
        # Deliberately coarse grid. Matching the stencil alone is insufficient.
        self.assertGreater(m["continuum"],1e-5)
        self.assertFalse(ok)
