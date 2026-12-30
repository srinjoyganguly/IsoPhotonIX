"""Three-line tests independent of the acquired cavities."""
from importlib.util import find_spec
import gzip
import json
import unittest

import numpy as np

from scripts import triplet_si30 as f


class Residual(unittest.TestCase):
    def test_registered_failures(self):
        d = json.loads(gzip.decompress(f.PLAN.with_name('triplet-si30.json.gz').read_bytes()))
        self.assertEqual(d['plan'],f.p.sha(f.PLAN))
        self.assertEqual(d['script'],f.p.sha(f.__file__))
        self.assertFalse(d['passed'])
        self.assertEqual(d['aperture'],[0,0])
        a,b,c,e = d['stages'][4:8]
        for v in (a,b,c,e):
            self.assertTrue(v['early'])
            self.assertLess(v['errors'][1],v['previous_test'])
        self.assertTrue(a['adjacent'])
        self.assertLess(c['min_line_rate'],0)
        for v in (b,e):
            self.assertEqual(v['missing'],[6,14,22])


@unittest.skipUnless(find_spec("scipy"),"SciPy required for nonlinear fits")
class Triplet(unittest.TestCase):
    def test_line_identity_and_forecasts(self):
        t = np.arange(1283)/8
        v = np.c_[f.START,[.003,.002,.0015]]
        def fields():
            return f.basis(t,v)@np.array([[1,-1,1],[0,0,0],[1,1,0],[0,0,0],
                                          [1,-1,-1],[0,0,0],[.01,-.02,.04]])
        result,p,_ = f.stage(np.c_[t,fields(),np.exp(-.002*t)])
        self.assertEqual(result['fail'],[])
        self.assertTrue(result['early'] and result['adjacent'])
        np.testing.assert_allclose(p,np.broadcast_to(v[1],p.shape),rtol=0,atol=1e-10)
        v[0,1] *= -1
        for z,ok in f.lines(t[:801],fields()[:801]):
            self.assertTrue(ok)
            np.testing.assert_allclose(z,v,rtol=0,atol=1e-10)
