import gzip
import importlib.util
import json
import unittest

import numpy as np

from scripts import lateral_si30 as m


class Lateral(unittest.TestCase):
    def test_orders(self):
        for w in (1.2,3.):
            b,k,_,v,a = m.plane(w,6,64)
            np.testing.assert_allclose(b.T@b/64,np.eye(6),atol=1e-14)
            self.assertAlmostEqual(v.real @ abs(a)**2/k,1.)
            self.assertEqual(np.count_nonzero(v.real),1 if w==1.2 else 2)
            self.assertTrue(np.all(v.imag>=0))

    def test_coverage(self):
        d = json.loads(gzip.decompress(m.PLAN.with_name('lateral-si30.json.gz').read_bytes()))
        self.assertEqual(d['code'],m.sha(m.__file__))
        self.assertEqual(d['plan'],m.sha(m.PLAN))
        self.assertEqual(d['film'],m.sha(m.film.__file__))
        self.assertEqual(len(d['rows']),5)
        for row in d['rows']:
            self.assertTrue(row['passed'])
            self.assertEqual(row['resolved'],bool(row['W']==3 and row['eta']))
            self.assertGreaterEqual(row['order'],1.75)
            self.assertLessEqual(row['closure'],1e-10)

    @unittest.skipUnless(importlib.util.find_spec('scipy'),'Scientific environment required')
    def test_slab(self):
        result = m.primary(3.,0.,12)
        np.testing.assert_allclose(result['s'][:,0],m.slab(3.),atol=1e-11,rtol=0)
        self.assertLess(result['closure'],1e-10)
        self.assertLess(result['third'],1e-20)
        self.assertGreater(np.ptp(result['t'][:,12]),5.)

    @unittest.skipUnless(importlib.util.find_spec('scipy'),'Scientific environment required')
    def test_diffraction(self):
        direct = m.primary(3.,.0005,24)
        ref = m.collocation(3.,.0005,4,24)
        self.assertLess(ref['heat'],1e-8)
        self.assertGreater(ref['third'],1e-8)
        self.assertLess(abs(ref['third']/direct['third']-1),.01)
