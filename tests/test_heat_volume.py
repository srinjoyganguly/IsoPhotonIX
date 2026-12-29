import gzip
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import check_heat_volume as h


class Heat(unittest.TestCase):
    def test_control(self):
        r=json.loads(gzip.decompress(h.OUT.read_bytes()))
        for key,p in (("model",h.model.__file__),("script",h.__file__),("protocol",h.P)):
            self.assertEqual(r[key],sha256(Path(p).read_bytes()).hexdigest())
        self.assertEqual([k for k,v in r["gates"].items() if not v],["heater_mesh"])
        coarse,fine=r["heater_peak_rise_k"]
        self.assertAlmostEqual(r["heater_mesh"],max(abs(a/b-1) for a,b in zip(coarse,fine)))
        self.assertGreater(r["heater_mesh"],.05)
        self.assertLess(r["max_balance"],1e-8)

    def test_fine(self):
        from scripts import check_heat_fine as f
        d=json.loads(gzip.decompress(f.OUT.read_bytes()))
        self.assertEqual(d["script"],f.digest(f.__file__))
        self.assertEqual(d["protocol"],f.digest(f.P))
        self.assertEqual(json.loads(f.P.read_bytes())["base"],f.digest(h.OUT))
        self.assertTrue(d["passed"] and d["source_monotone"] and d["contract"])
        self.assertLess(max(d["local"],d["balance"]),1e-8)
        self.assertLess(max(d["mesh"]),.05)
        self.assertLess(d["time"],.02)

    @unittest.skipUnless(find_spec("scipy"),"SciPy required")
    def test_contact(self):
        box=[1,2,3]
        q=np.full((1,1,1),2e12)
        faces=[0,1e6,0,0,0,0]
        d=h.model.solve(box,q,5,2e6,300,300*np.ones(6),faces,1e-6,6)
        # 0.5 um to the contact in series with 1e-6 m^2 K/W.
        self.assertAlmostEqual(d["steady_k"].item(),302.2)
        t=d["temperature_k"].ravel()
        np.testing.assert_allclose(t,302.2-2.2*(2.2/3.2)**np.arange(7),atol=1e-11,rtol=0)
        np.testing.assert_allclose(12e-6*np.diff(t),d["storage_w"],rtol=1e-10)
        for bad in ([0]*6,[-1]*6,[np.nan]*6):
            with self.assertRaises(ValueError):
                h.model.solve(box,q,5,2e6,300,[300]*6,bad)
