"""Checks on signed flux normalisation, cancellation and exclusions."""
from importlib.util import find_spec
import unittest

import numpy as np

from scripts import budget_si30 as b


class Budget(unittest.TestCase):
    @unittest.skipUnless(find_spec("scipy"),"SciPy required for nonlinear fits")
    def test_offset_and_signed_growth(self):
        o = b.f.o
        t = np.arange(801)/8
        lines = np.array([[.643,.001],[.669,-.002]])
        signal = o.p.basis(t,lines)@np.array([[1,0],[0,1],[.1,.2],[.2,0]])
        ref = o.p.fit(t,signal)
        for x,y in zip(o.solve(t,signal,False)[:2],ref[:2]):
            np.testing.assert_array_equal(x,y)
        for p in o.solve(t,signal+[.5,-.1],True)[:2]:
            np.testing.assert_allclose(p,lines,rtol=0,atol=1e-10)
        with self.assertRaises(ValueError):
            o.solve(t,signal*[1.,0.],True)

    def test_partition(self):
        a = np.zeros((801,13))
        t = a[:,0] = np.arange(801)/8
        a[:,4] = np.exp(-.01*t)
        a[:,5:] = a[:,4,None]*np.array([2,2,1,-2,3,4,1,1])*.001
        v = b.partition(a,0,b.f.integrate(a,0))
        np.testing.assert_allclose(v,[.01,0,.002,-.001,.007,.002],atol=1e-14,rtol=0)
        gap,parts,err = b.terms(v,.012)
        self.assertAlmostEqual(gap,.01)
        self.assertLess(err,1e-14)
        np.testing.assert_allclose(parts,[.002,0,.002,-.001,.007],atol=1e-14,rtol=0)

    def test_cancellation(self):
        g = np.ones((2,24))
        p = g[...,None]*np.array([0,0,.9,-.1,.2])
        self.assertEqual(b.score(g,p,True)['passed'],[False,False,True,False,False])
        self.assertFalse(any(b.score(g,p,False)['passed']))
        dropped = g.copy()
        dropped[1,3] = np.nan
        score = b.score(dropped,p,True)
        self.assertFalse(any(score['passed']))
        self.assertEqual(score['available'],47)
        p[0,1] = [0,0,1.3,-.5,.2]
        self.assertFalse(any(b.score(g,p,True)['passed']))
        with self.assertRaises(ValueError):
            b.terms(np.ones(6),1.)
