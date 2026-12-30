import gzip
import json
import unittest

import numpy as np

from scripts import score_grating_si30 as s


class Trace(unittest.TestCase):
    def test_integrate(self):
        t = np.array([-1., 0., 1., 3.])
        self.assertAlmostEqual(s.mean(t,abs(t),-1,2),5/6)
        self.assertTrue(np.isnan(s.mean(t,t,2,4)))

    def test_bounds(self):
        for p in (1,2):
            y = s.f.profiles(s.f.means(136,p))
            lo,hi = s.bounds(y[None],p)
            self.assertLessEqual(lo,0)
            for k in range(109,164):
                self.assertLessEqual(abs(s.f.profiles(s.f.means(k,p))-y).max(),hi)

    def test_missing_window(self):
        d = json.loads(gzip.decompress((s.f.DOC/'grating-si30.json.gz').read_bytes()))
        self.assertEqual(d['code'],s.f.digest(s.__file__))
        self.assertLess(d['rise'][0],20)
        self.assertGreater(d['rise'][1],20)
        self.assertEqual(np.sum(d['available']),5)
        self.assertIsNone(d['errors']['136'][0][2][1])
        self.assertGreater(d['envelope'][1][0],.15)
