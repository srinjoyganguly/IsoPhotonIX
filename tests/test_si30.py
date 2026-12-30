"""Offline checks on frozen silicon predictions and the published 633 nm control."""
from decimal import Decimal as D
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import score_si30 as s


class SiliconAnchor(unittest.TestCase):
    def test_thickness_axis_and_inversion(self):
        self.assertEqual(s.W.sum(),108)
        x = s.average()
        # Equation 12 matches the *order* of Table 4, which labels k oppositely.
        np.testing.assert_array_equal(x.round(2),s.X)
        self.assertGreater(abs(x-s.X[::-1]).max(),.1)
        self.assertEqual(round(s.A.mean()),3105)
        for m,z in [(2,s.X[::-1]),(1,x)]:
            rec = s.reduction(z)
            self.assertEqual(np.sum(rec["table5_rounding_overlap"]),m)
            self.assertLess(abs(rec["mean_k"]-.01564),.00002)
            # Complex field attenuation through the film in SI units.
            k = np.asarray(rec["alpha_cm"])*s.SCALE
            e = (1-s.R)*np.exp(2j*np.pi*(3.87+1j*k)*(z+s.DH)*1e-6/633e-9)
            np.testing.assert_allclose(abs(e)**2,s.T,rtol=1e-13)

    def test_anchor(self):
        src = s.f.DOC/"anchor-si30-forecast.json.gz"
        self.assertEqual(s.f.digest(src),s.FROZEN)
        d = json.loads(gzip.decompress(src.read_bytes()))
        out = json.loads(gzip.decompress((s.f.DOC/"anchor-si30.json.gz").read_bytes()))
        self.assertEqual(d["code"]["forecast_si30.py"],s.f.digest(Path(s.f.__file__)))
        self.assertEqual(out["script"],s.f.digest(Path(s.__file__)))
        self.assertEqual(out["forecast"],s.FROZEN)
        self.assertEqual(d["plan"],s.f.digest(s.f.PLAN))
        self.assertEqual(out["midpoint_nm"],d["targets"][1:])
        self.assertEqual(len(out["models"]),12)
        for label,group in d["models"].items():
            for name,v in group.items():
                if "fit" in v:
                    self.assertEqual(v["fit"]["trained_nm"],[570,590,600,620,630,650,660,680,690])
                row = out["models"][label+"_"+name]
                k = D(str(v["k"][0]))
                def passes(a):
                    return abs(k-a)<=min(D(".0005"),a*D(".15"))
                flags = [passes(D(".01564")),passes(D(".01533")) and passes(D(".01595"))]
                self.assertEqual(row["anchor"],[str(int(b)) for b in flags])
                self.assertFalse(any(row["midpoints"][1][i]=="1" and not ok
                                     for i,ok in enumerate(out["midpoint_endpoint_feasible"])))
        self.assertFalse(out["models"]["J_refined"]["fit"])
        self.assertEqual(out["models"]["G_linear_k"]["anchor"][0],"0")
        self.assertTrue(all(row[0]=="1" for row in out["models"]["G_linear_k"]["means"]))

    def test_changed_forecast_and_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/"invalid"
            p.write_bytes(b"new predictions")
            with self.assertRaisesRegex(ValueError,"Unregistered"):
                s.assess(p,p)
        self.assertEqual(s.gates(.002,.00231,.00001),["0","0"])
        self.assertEqual(s.gates(.02,.02048,.0001),["1","0"])
        with self.assertRaises(ValueError):
            s.gates(.001,.001,.00095)
