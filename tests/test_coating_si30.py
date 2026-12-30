"""Independent controls on the constrained angle trade-off."""
import gzip
import json
import unittest

import numpy as np

from scripts import score_coating_si30 as s

m = s.m


class CoatingAngles(unittest.TestCase):
    def test_brewster_and_domain(self):
        a = np.degrees(np.arctan(1.5))
        for f in (m.matrix,m.objective):
            n = np.array([1.,1.5,1.5])
            self.assertLess(f(n,[.12],[1.55],a,True)[0][0],1e-27)
            with self.assertRaises(ValueError):
                f(n[::-1],[.12],[1.55],a,False)

    def test_projection(self):
        vertices = np.vstack([np.eye(3),np.zeros(3)])*m.SLACK+m.LOW
        for u in np.random.default_rng(243).normal(size=(50,3)):
            x = m.project(u)
            self.assertTrue(np.all(x>=m.LOW) and x.sum()<=m.TOTAL+1e-12)
            self.assertLess(np.max((vertices-x)@(u-x)),1e-12)

    def test_frozen_selection_and_loss(self):
        d = s.read()
        n,w,_ = m.inputs()
        v = json.loads(gzip.decompress(m.PLAN.with_name("coating-si30-validation.json.gz").read_bytes()))
        self.assertEqual(v["script"],m.sha(s.__file__))
        self.assertEqual(v["design"],s.PIN)
        self.assertFalse(set(w)&set(s.FRESH))
        x = np.array(d["d"])
        sel = (m.means(n,x[:9],w)/m.LIMITS).max(1).argmin()
        self.assertEqual(sel,v["chosen"])
        self.assertTrue(v["checks"]["numerics"])
        self.assertFalse(v["passed"])
        self.assertEqual(sum(t<0 for t in v["train_fresh_scalar_minus_grid"][1]),7)
        for j,t in enumerate([0,45]):
            p = np.sqrt(n**2-np.sin(np.radians(t))**2)
            powers = [m.c.continuity(y,x[sel]*(p/y)[1:-1],s.FRESH)[0] for y in (p,n*n/p)]
            self.assertAlmostEqual(np.mean(powers),v["fresh_0_45"][sel][j],13)
        self.assertTrue(all(a>.98>b for a,b in v["wilson95_lower"]))

    def test_simplex_exclusion_and_corners(self):
        from itertools import product
        from scripts import bound_coating_si30 as b

        out = b.certify()
        doc = json.loads(gzip.decompress(m.PLAN.with_name("coating-si30-bound.json.gz").read_bytes()))
        self.assertEqual(out["script"],doc["script"])
        self.assertEqual(out["plan"],doc["plan"])
        self.assertEqual(out["examined_kept"][-1][1],0)
        self.assertAlmostEqual(out["lower"],doc["lower"],12)
        self.assertGreater(out["lower"],.010001)
        n,w,_ = m.inputs()
        x = np.asarray(s.read()["d"])
        offsets = np.array(list(product((-1,1),repeat=3)))
        for h in (1e-6,.00025,.0075):
            lower,err = b.bound(n,x,w,h)
            direct = m.means(n,x[:,None,:]+h*offsets,w)[:,:,1]
            self.assertTrue(np.all(direct>=lower[:,None]))
            self.assertLess(err,1e-11)
