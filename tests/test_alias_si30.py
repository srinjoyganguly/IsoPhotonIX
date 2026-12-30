import gzip
import json
import unittest

import numpy as np

from scripts import alias_si30 as s, probes_si30 as p


class Aliases(unittest.TestCase):
    def test_map(self):
        x = s.w.ANGLE
        e = np.cos(x[:,None]*[0,9,12,13,14,18,32,64]).sum(1)
        xy = np.tile(e[:,None]*s.w.RADIAL,(1,3,1,1))
        for n in (64,128):
            b,z,q = s.bands(xy,n)
            np.testing.assert_allclose(b,1)
            np.testing.assert_allclose(z,[[4,2,2]])
            np.testing.assert_allclose(q,[[0,1,1]],atol=1e-13)
            np.testing.assert_allclose(z@s.MAP,[[8,-4,2]])

    def test_decisions(self):
        def check(script):
            f = s.PLAN.with_name(script.__name__.split('.')[-1].replace('_','-')+'.json.gz')
            d = json.loads(gzip.decompress(f.read_bytes()))
            self.assertEqual(d['code'],s.w.sha(script.__file__))
            return d
        a,b = check(s),check(p)
        self.assertEqual(a['sign'],[1])
        self.assertFalse(a['attributed'] or a['nearest'])
        self.assertTrue(b['passed'])
        self.assertTrue(np.all(np.diff(b['upper'])<0))
