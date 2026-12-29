import gzip
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import check_weak_poles as w


class WeakPoles(unittest.TestCase):
    def test_support(self):
        n=32
        a,b=np.zeros((2,4,n,n,2))
        high=(-1.)**np.arange(n)
        a[0,:,:,0]=a[1,:,:,1]=(1+high)/n
        b[2,:,:,0]=1/n
        b[3,:,:,1]=high/n
        p=w.support(a,b,np.eye(2))
        np.testing.assert_allclose(p["add_low"],[0,1],atol=1e-10)
        np.testing.assert_allclose(p["add_high"],[1,0],atol=1e-10)
        # A small high-band drive on a unit DC signal must survive projection.
        b[2,:,:,0]+=1e-9*high/n
        np.testing.assert_allclose(w.support(a,b,np.eye(2))["add_low"],[1e-9,1],rtol=0,atol=1e-13)
        with self.assertRaises(ValueError):
            w.floor(np.ones((8,2)),np.zeros((8,2)))

    def test_records(self):
        v=json.loads(gzip.decompress((w.DOC/"vector-eme-weak-poles.json.gz").read_bytes()))
        self.assertEqual(v["worker"],w.digest(Path(w.__file__)))
        self.assertEqual(v["protocol"],w.digest(w.RULE))
        for p,h in json.loads(w.RULE.read_bytes())["pins"].items():
            self.assertEqual(w.digest(Path(p)),h)
        self.assertLessEqual(v["fft_shift"],.001)
        for window in v["windows"]:
            bounds=window["bounds"]
            self.assertLess(bounds["stencil_error"],1e-9)
            for k in ("guided","canonical","add_low","add_high"):
                self.assertGreater(min(bounds[k]),.10)
            for port in window["ports"]:
                self.assertLess(abs(port["phase"]),.08)
                self.assertLess(abs(port["flux_excess"]),.02)
                self.assertGreater(port["dT"],.02)
                self.assertGreater(port["dr"],.01)
                self.assertGreater(port["relative"],.25)
