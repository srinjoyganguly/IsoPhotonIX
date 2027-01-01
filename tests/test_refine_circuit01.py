import unittest

import numpy as np
from scripts import refine_circuit01 as d


class TwoSided(unittest.TestCase):
    def test_fixed_beta(self):
        try:
            import scipy
        except ImportError:
            self.skipTest("Requires SciPy")
        wave = 1.55
        args = [None,wave,False,8,[.6,1.2],0]
        a,b,eps = d.y.geometry(None,*args[2:])
        indices,f = d.y.fixed(a,b,eps,wave,1)
        beta = indices[0]*2*np.pi/wave
        u = f[0].copy()
        u[-1] += 1e-9
        rows,change = d.refine((a,b),eps,u,wave,indices[0])
        self.assertGreater(change,0)
        self.assertEqual(len(rows),2)
        before = d.r.gauss.reconstruct(a,b,eps,u,beta)[0]
        err = d.r.field(before,(a,b),args,indices[0],0)[1]["residual"]
        for v,check in rows:
            self.assertLess(check,1e-10)
            after = d.r.field(v,(a,b),args,indices[0],0)[1]["residual"]
            self.assertLess(after,err/100)
            np.testing.assert_allclose(v,f[0],rtol=0,atol=1e-9)
        with self.assertRaises(ValueError):
            d.refine((a,b),eps,u,wave,-indices[0])
