import gzip
import json
import unittest

import numpy as np

from scripts import score_diffraction_si30 as s


class Diffraction(unittest.TestCase):
    def test_linear_field(self):
        a = (1+2j)*np.linspace(0,1,9)
        k = np.array(s.K)
        d,b = s.integrated(a,k)
        np.testing.assert_allclose(d,5*s.g.means(k,2).T,rtol=1e-12)
        np.testing.assert_allclose(b,(1+2j)*s.g.means(k,1).T,rtol=1e-12)
        y = s.g.profiles(s.g.means(136,2))
        self.assertLessEqual(s.lower(a,y[None]),0)
        with self.assertRaises(ValueError):
            s.lower(a[::-1],y[None])

    def test_uniform(self):
        z = s.w.solve(lambda t: 3+.06j+0*t,5,0,3,True)
        self.assertLess(max(map(abs,z)),1e-12)

    def test_limits(self):
        r = json.loads(gzip.decompress((s.g.DOC/'diffraction-si30.json.gz').read_bytes()))
        self.assertEqual(r['code'],s.g.digest(s.__file__))
        self.assertTrue(r['numerical'])
        self.assertEqual(r['available'],5)
        self.assertFalse(any(r['static_pass']))
        y = np.asarray(r['rows'])
        self.assertEqual(y.shape,(8,15))
        self.assertTrue(np.all((y[:,2]>.15)&(y[:,8]<.05)&(y[:,12]<10)))
