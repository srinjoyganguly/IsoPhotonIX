import unittest

import numpy as np

from scripts.check_lossy_balance import terms
from scripts.reduce_lossy_padding import compare,rates,more,run


class LayerTests(unittest.TestCase):
    def test_periodic_and_stretched(self):
        rng=np.random.default_rng(40)
        e=rng.normal(size=(3,60,60))+1j*rng.normal(size=(3,60,60))
        h=e[[0,2,1]].copy()
        h[1]*=-1
        eps=np.ones_like(e)
        a=rates(e,h,eps,20,.4)
        b=terms(e,h,eps,20)
        np.testing.assert_allclose(a["stretch"],b["stretch_yz"],atol=1e-13)
        np.testing.assert_allclose(a["null"],[0.,0.],atol=1e-13)
        self.assertEqual(rates(e,h,eps,20,0.)["total"],0.)

    def test_unmatched_pair_is_ineligible(self):
        x=[np.ones((4,3,3))]*2
        a=([1+2j,1+3j],x,False)
        d=compare(a,a,edge=True)
        self.assertIsNone(d["decreases"])
        self.assertIsNone(d["tests"][2]["passed"])
    def test_same_strip_sampling_across_layers(self):
        for r,i in (*run.RUNS,*more.RUNS):
            _,guide,p=more.spec(r,i,.001)
            self.assertEqual(guide["size_um"],[.5,.22])
            self.assertEqual(p["grid"],[round(w*r) for w in p["span_um"]])
            self.assertEqual((p["grid"][0]-3*r)%2,0)
            if i!=4:
                self.assertAlmostEqual(p["span_um"][0]/2-p["pml_um"],1.35 if i in (2,3,5,8) else 1.10)
