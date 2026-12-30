import unittest

import numpy as np
from scripts import review_bend30_cuts as r


class Cuts(unittest.TestCase):
    @staticmethod
    def trace(shift):
        parity=np.stack([np.exp(1j*np.r_[0,np.cumsum(shift+p*r.L)]) for p in (.02,-.03)],axis=1)
        fields=parity@np.array([[.5,.5],[.5,-.5]])
        v=fields.reshape(22,1,1)*np.ones((2,3))
        h=parity[-1,:,None,None]*np.ones(3)
        return v,h

    def test_branch(self):
        d=np.where(r.L==3,.08,0.)
        _,_,a=r.samples(*self.trace(0))
        tests,_,b=r.samples(*self.trace(.4*r.L+d))
        self.assertFalse(any(v[2] for v in tests.values()))
        t,p=r.compare(a,b,np.full(3,7.6))
        np.testing.assert_allclose(p["bend"],.32)
        self.assertFalse(t["bend_error"][2])
        self.assertEqual(t["gap_error"][2],list(range(12)))

    def test_midpoint(self):
        x,h=self.trace(0)
        x[10:12,1]*=np.exp(.3j)
        t,_,_=r.samples(x,h)
        self.assertEqual(len(t["half"][2]),6)
        self.assertEqual(len(t["eh"][2]),12)
        self.assertFalse(t["endpoint"][2])
        x[4]=x[5]
        with self.assertRaises(ValueError):
            r.samples(x,h)
