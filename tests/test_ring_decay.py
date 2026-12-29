from importlib.util import find_spec
import unittest

import numpy as np

from scripts import review_ring_decay as r


class Decay(unittest.TestCase):
    @unittest.skipUnless(find_spec("scipy"),"SciPy required")
    def test_sign(self):
        t=np.arange(801)/8
        for k in (.025,-.025):
            pair=r.fit(t,np.exp(-k*t/2)*np.cos(2*np.pi*.65*t+.7))
            for p in pair:
                np.testing.assert_allclose(p,[.65,k,0],atol=1e-8,rtol=0)
            self.assertEqual(r.field_ok(.025,pair),k>0)
        self.assertEqual(r.fit(t,t*0)[0],"dark")
        self.assertEqual(r.fit(t,t*0+1)[0],"rank")
        self.assertEqual(r.fit(t,np.exp(-.01*t)+np.exp(-.03*t))[0],"real")

    def test_excess(self):
        a=np.ones((2,2,9,2,2))
        a[:,1,...,1]=1.1
        self.assertEqual(list(r.matched(a).values()),[36]*4+[18])
        a[0,1,...,1]=1.13
        self.assertEqual(r.matched(a)["excess"],0)
