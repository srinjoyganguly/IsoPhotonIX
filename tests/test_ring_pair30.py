import unittest

import numpy as np

from scripts.ring_pair30 import fit


class FrequencyPair(unittest.TestCase):
    def test_single_and_pair_with_remote_lines(self):
        t=np.arange(0,3000,5)
        rng=np.random.default_rng(4)
        for second in (1552,1550.25):
            nm=np.array([1549.75,second,1516,1521,1524,1572,1581,1587])
            roots=2j*np.pi*(1/1.55-1000/nm)-.001
            x=np.exp(t[:,None]*roots)@np.exp(6j*rng.random((8,5)))
            _,m=next(fit(t,x,350,[0,1,2],48,1550))
            self.assertTrue(m["accepted"])
            np.testing.assert_allclose(m["pair"],nm[abs(nm-1550)<=1],atol=1e-8,rtol=0)
