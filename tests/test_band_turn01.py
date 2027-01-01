"""No raw archives required to check the signed band ledger and prefix gating."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np


class Band(unittest.TestCase):
    def test_band_and_extrema(self):
        root=Path(__file__).resolve().parents[1]
        ev=root/"docs/verification"
        def sha(p):
            return sha256(p.read_bytes()).hexdigest()
        failures={12:(533,847),16:(294,300),20:(69,0),24:(3,0),28:(0,0)}
        for kind,starts in (("band",(12,16)),("extent",(20,24,28))):
            r=json.loads(gzip.decompress((ev/(kind+"-turn01.json.gz")).read_bytes()))
            self.assertEqual(sha(root/"scripts/band_turn01.py"),r["code"])
            self.assertEqual(sha(ev/"band-turn01.md"),r["plan"])
            self.assertEqual(sha(ev/"pair-turn01.json.gz"),r["parent"])
            if kind=="extent":
                self.assertEqual(sha(ev/"extent-turn01.md"),r["extension"])
            self.assertEqual(len(set(r["forecasts"].values())),36*len(starts))
            for order in (1,2):
                for n in starts:
                    rows=[t for x in r["cases"].values() for t in x[f"{order}-{n}"]]
                    self.assertEqual(len(rows),18)
                    checked,bad,raw=np.array([t["counts"] for t in rows]).sum(0)
                    self.assertEqual(checked.tolist(),[17952,17952,17952,17244])
                    self.assertTrue((bad<=raw).all())
                    self.assertEqual(sum(t["joint"] for t in rows),failures[n][order-1])
                    peaks=[p for t in rows for p in t["peaks"] if p[-1]]
                    self.assertEqual(len(peaks),45)
                    self.assertEqual(sum(abs(p[3])<=.02 for p in peaks),45 if order==2 else
                                     {12:21,16:33,20:36,24:45,28:45}[n])
                    self.assertTrue(all(abs(p[2])<=.30 and p[-3] and p[-2] for p in peaks))
                    self.assertEqual(sum(abs(p[4])<=.10 for p in peaks),41 if (order,n)==(2,12) else 45)
                    if (order,n)==(2,16):
                        self.assertEqual(raw.tolist(),[300,0,0,0])
                    if failures[n][order-1]==0:
                        self.assertFalse(raw.any())
                        for t in rows:
                            for i,limit in ((0,.02),(1,.10),(2,.005),(5,1)):
                                self.assertLess(abs(t["maximum"][i][1]),limit)

    def test_shortened_only(self):
        try:
            from scripts.band_turn01 import packets,W
        except ModuleNotFoundError as exc:
            if exc.name=="scipy":
                self.skipTest("SciPy required")
            raise
        t=np.arange(1,400)*.5
        v=np.ones((len(t),5))
        with self.assertRaisesRegex(ValueError,"prefix length"):
            packets(t,v,np.ones(len(W)),0,1)
        out=packets(t[:340],v[:340],np.ones(len(W)),0,1)
        np.testing.assert_allclose(out.sum(1),.5*np.exp(2j*np.pi*t[:340]/W[:,None]).sum(1),atol=1e-11,rtol=0)
