"""Check the native root scores and recompute the complex drop without NumPy."""
import cmath
import gzip
import hashlib
import json
import math
from pathlib import Path
import unittest


class Turns(unittest.TestCase):
    def test_first_three(self):
        root = Path(__file__).resolve().parents[1]
        ev = root/"docs/verification"

        def load(stem):
            return json.loads(gzip.decompress((ev/(stem+".json.gz")).read_bytes()))

        result = load("turn01")
        for k, path in (("plan",ev/"turn01.md"), ("code",root/"scripts/turn01.py")):
            self.assertEqual(result[k], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(set(result["raw"]), {f"{r}-{i}" for r in (24,28) for i in range(3)})
        hits, all_hits = [0]*3, [0]*3
        worst = [0.]*4
        admitted = 0
        for key, row in result["raw"].items():
            r, j = key.split("-")
            doc = load("ring-quarter01" if j=="1" else "ring-grid-z-result")["meshes"][r]
            target = doc[("zero","quarter","half")[int(j)]]["peaks"]
            self.assertEqual(row["waves_nm"],[p["wavelength_um"]*1000 for p in target])
            self.assertEqual(row["eligible"],[p["qualified"] for p in target])
            self.assertEqual(len(row["roots"]),3)
            for i, channel in enumerate(row["roots"]):
                self.assertEqual(len(channel),9)
                for pair in channel:
                    self.assertEqual(len(pair),2)
                    for lo,hi,n,roots in pair:
                        self.assertTrue(-math.pi/4 < lo <= hi < 0 and n >= 3)
                        self.assertEqual(len(roots),3)
                        self.assertTrue(roots[0][0]<roots[1][0]<roots[2][0])
                        for k,(wl,amp,phase,bits,valid) in enumerate(roots):
                            self.assertTrue(0 < amp < 1 and abs(phase)<=1e-8 and bits==7 and valid)
                            self.assertLessEqual(abs(wl-row["waves_nm"][k]),.30)
                            if target[k]["qualified"]:
                                worst[i] = max(worst[i],abs(wl-row["waves_nm"][k]))
                    for x,y in zip(pair[0][-1],pair[1][-1],strict=True):
                        self.assertLessEqual(abs(x[0]-y[0]),.30)
            self.assertEqual(len(row["packets"]),9)
            for packets in row["packets"]:
                for p, observed, (abc,mask) in zip(target,row["full"],packets,strict=True):
                    a,b,c = map(lambda x:complex(*x), abc)
                    full = complex(*observed)
                    self.assertLessEqual(abs(abs(full)**2-p["drop_power"]),1e-10)
                    self.assertTrue(mask == 7 and 0 < abs(b/a) < 1)
                    pred = a*a/(a-b)
                    self.assertGreaterEqual(min(abs(pred),abs(full)),.02)
                    delta = abs(c-b*b/a)
                    ok = (delta<=.005,abs(abs(pred)**2-abs(full)**2)<=.02,
                          abs(cmath.phase(pred/full))<=.10)
                    admitted += p["qualified"]
                    for i, passed in enumerate(ok):
                        all_hits[i] += passed
                        if p["qualified"]:
                            worst[3] = max(worst[3],delta)
                            hits[i] += passed
        self.assertEqual(admitted,135)
        for name in ("drop","east","top"):
            self.assertEqual(result["scores"][name],[[135,135,162]]*3)
        self.assertEqual(hits,[135,20,128])
        self.assertEqual(result["scores"]["reconstruction"],[[x,135,y] for x,y in zip(hits,all_hits)])
        for value, estimate in zip(worst,(.095874,.145254,.271464,.001030),strict=True):
            self.assertAlmostEqual(value,estimate,places=6)
