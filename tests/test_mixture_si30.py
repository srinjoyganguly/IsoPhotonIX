import gzip
import json
import unittest

import numpy as np

from scripts import mixture_si30 as f


class Angular(unittest.TestCase):
    def test_phase(self):
        angles = np.array([0,np.pi,-np.pi/2])[:,None]
        wave = np.exp(1j*angles*np.arange(12,15))
        field = (wave+wave.conj())/2
        field[1] *= -1
        np.testing.assert_allclose(f.WEIGHTS, field, atol=1e-14)

    def test_comparisons(self):
        d = json.loads(gzip.decompress(f.PLAN.with_name('mixture-si30.json.gz').read_bytes()))
        self.assertEqual(f.m.sha(f.__file__),d['code'])
        self.assertEqual(len(d['cases']),6)
        for pair in d['cases'].values():
            for v in pair.values():
                self.assertEqual(v['matches'],[72,72])
                self.assertFalse(v['fail'] or v['growth'] or v['unresolved'])
                self.assertTrue(v['early'] and v['adjacent'])
