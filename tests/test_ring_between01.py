import importlib.util
import unittest
from fractions import Fraction as F
from itertools import product

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("scipy"),"needs ring science environment")
class BetweenTest(unittest.TestCase):
    def test_moments(self):
        from scripts.ring_between01 import bounds
        # Exact optimum is the minimum total axis + diagonal weight.
        rows=[("support",np.array([1.,1.,0.,0.])),("zero",np.zeros(4))]
        self.assertTrue(bounds(rows)["passes"])
        for mode in ("second","both"):
            optimum=bounds(rows,mode)
            self.assertTrue(optimum["excluded"])
            self.assertEqual(sum(map(F,optimum["candidate"][:2])),F(527,1152))
            self.assertAlmostEqual(optimum["lower_nm"],527/1152)

    def test_all_lateral_translations(self):
        from scripts.ring_between01 import evaluate,MODES
        rng=np.random.default_rng(51267)
        d=rng.normal(size=(4,4,2))
        d[0]=d[0,0]
        window=rng.normal(size=9)
        scale=np.array([.1,1.,3.,.2])
        rows={k:[] for k in MODES}
        score=evaluate("test",d,scale,1.,window,rows)
        w=np.array([527,527,625,625])/2304
        direct=np.array([sum(w[a]*d[a,j,c] for a,j in enumerate((0,*js)))*s
                         for js,c,s in product(product(range(4),repeat=3),range(2),scale)])
        error=abs(direct[:,None]-window)
        self.assertEqual(score["rules"]["cubic"]["windows"]["passed"],(error<=.3).sum())
        self.assertAlmostEqual(error.max(),max(row@w for _,row in rows["windows"]))
