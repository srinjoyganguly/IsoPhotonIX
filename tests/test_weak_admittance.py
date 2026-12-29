import gzip
import json
import unittest
from importlib.util import find_spec

import numpy as np

from scripts import check_weak_admittance as w


class Admittance(unittest.TestCase):
    @unittest.skipUnless(find_spec("scipy"),"SciPy is required for native quadrature")
    def test_causal_branch(self):
        from scipy.sparse import diags
        a=np.array([.1,1,30,-7,-8100,100j])
        r=w.root(diags(a,format="csc"),np.eye(len(a)),96)
        np.testing.assert_allclose(r,np.diag(1/np.sqrt(a)),rtol=1e-10)

    def test_control(self):
        d=json.loads(gzip.decompress((w.DOC/"vector-eme-admittance.json.gz").read_bytes()))
        self.assertEqual(d["script"],w.digest(w.Path(w.__file__)))
        self.assertEqual(d["protocol"],w.digest(w.PLAN))
        base=d["floor_flux_gate"]["guided"][0]
        np.testing.assert_allclose(base,[.26989143309371,.26152242198730],atol=1e-11,rtol=0)
        self.assertTrue(d["valid"])
        self.assertTrue(d["prediction"])
        self.assertTrue(np.all(np.asarray(d["errors"])<=[1e-6,1e-6,1e-7]))
        self.assertEqual([s for s,row in d["floor_flux_gate"].items() if row[-1]],["joint"])
        self.assertLess(d["qr"],1e-9)
        for a,b,c in d["floor_flux_gate"].values():
            self.assertEqual(c,max(a)<=.10 and max(b)<=1.02)
