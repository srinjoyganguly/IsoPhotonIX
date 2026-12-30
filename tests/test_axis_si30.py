import gzip
import json
import unittest

import numpy as np

from scripts import score_axis_si30 as q


class Axis(unittest.TestCase):
    def test_reference(self):
        a = q.search.a
        f = a.f.PLAN.with_name('axis-si30-audit.json.gz')
        d = json.loads(gzip.decompress(f.read_bytes()))
        self.assertEqual(q.m.sha(f),q.search.AUDIT)
        self.assertEqual(q.m.sha(a.__file__),d['source'])
        t = np.array(d['scores'])
        ref = np.mean(d['counts'],0)/65536
        self.assertTrue(a.converged(t[:,1,[3,5]]))
        np.testing.assert_allclose(t[:,1,5,0].ravel(),ref,atol=.0007,rtol=0)
        self.assertLess(t[0,0,0,0,0],t[1,0,0,0,0])
        self.assertGreater(t[0,1,0,0,0],t[1,1,0,0,0])

    def test_fresh(self):
        self.assertEqual(len(q.W),2048)
        self.assertGreater(abs(q.W[:,None]-q.p.W).min(),.000048)
        f = q.search.f.PLAN.with_name('axis-si30-validation.json.gz')
        d = json.loads(gzip.decompress(f.read_bytes()))
        self.assertEqual(d['pin'],q.PIN)
        self.assertEqual(d['script'],q.m.sha(q.__file__))
        for i,pairs in enumerate(d['pairs']):
            for j,(gain,loss) in enumerate(pairs):
                self.assertEqual(d['rows'][0]['laws'][j]['joint'],
                                 d['rows'][i+1]['laws'][j]['joint']+gain-loss)
