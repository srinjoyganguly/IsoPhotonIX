import gzip
import json
import unittest

import numpy as np

from scripts import score_angular_si30 as s

w = s.w


class Angular(unittest.TestCase):
    def test_radial(self):
        p = w.ANGLE
        u = np.cos(13*p)+.4*np.sin(13*p)+3*np.cos(12*p)+2*np.cos(14*p)
        xy = (u[:,None]*w.RADIAL+5*np.c_[np.cos(p),-np.sin(p)])[None,None]
        for n in (64,128):
            np.testing.assert_allclose(s.project(xy,n),1+.4j,atol=1e-13,rtol=0)

    def test_calibration(self):
        a = np.zeros((1603,781))
        a[:,0] = np.arange(len(a))/8
        old = a[:1283,:13].copy()
        w.confirm(a,old)
        a[0,1] = -0.
        with self.assertRaises(ValueError):
            w.confirm(a,old)
        a[0,1] = 0.
        a[-1,13+257] = .01
        with self.assertRaises(AssertionError):
            w.confirm(a,old)

    def test_receipt(self):
        path = w.PLAN.with_name('angular-si30.json.gz')
        d = json.loads(gzip.decompress(path.read_bytes()))
        self.assertEqual(d['scorer'],w.sha(s.__file__))
        self.assertEqual(d['worker'],w.sha(w.__file__))
        self.assertEqual(d['plan'],w.sha(w.PLAN))
        self.assertEqual(d['mesh'],[[18,18]]*2)
        self.assertTrue(d['complete'] and d['cart'] and d['far'])
        self.assertFalse(d['cyl'])
        for x in d['stages']:
            self.assertEqual(x['cyl'],[18,0])
            self.assertEqual(x['reverse'],[108,108])
