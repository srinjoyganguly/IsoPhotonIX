import cmath
import gzip
from hashlib import sha256
import json
from pathlib import Path
import unittest


class Late(unittest.TestCase):
    def test_two_samplings(self):
        root=Path(__file__).resolve().parents[1]
        ev=root/"docs/verification"
        def load(stem,prior):
            report=json.loads(gzip.decompress((ev/(stem+"-turn01.json.gz")).read_bytes()))
            for k,p in (("code",root/f"scripts/{stem}_turn01.py"),("plan",ev/(stem+"-turn01.md")),
                        ("prior",ev/(prior+"-turn01.json.gz"))):
                self.assertEqual(sha256(p.read_bytes()).hexdigest(),report[k])
            return report
        long=load("late","extent")
        fine=load("peak","late")
        self.assertEqual(len(set(long["files"].values())),18)
        self.assertEqual(len(long["cases"]),6)
        count=0
        for k,trials in long["cases"].items():
            self.assertEqual(len(trials),3)
            for raw,(stable,dense) in zip(trials,fine["cases"][k],strict=True):
                self.assertEqual(raw["eligible"],[1003]*4)
                self.assertLess(raw["max_root"],1)
                self.assertEqual(stable,483)
                self.assertEqual(len(raw["six"]),6)
                self.assertLessEqual(max(raw["six"]),.02)
                if k.startswith("2"):
                    self.assertEqual(raw["raw"],[0]*4)
                else:
                    self.assertGreater(raw["miss"][2],0)
                for i,(coarse,(terms,a,b,passed,supported)) in enumerate(zip(raw["peaks"],dense,strict=True)):
                    self.assertTrue(all(coarse[3:]))
                    self.assertLess(abs(cmath.phase(cmath.exp(1j*(sum(terms)-coarse[2])))),1e-9)
                    self.assertLessEqual(max(abs(a[j]-b[j]) for j in (0,1)),2)
                    for p in (a,b):
                        self.assertAlmostEqual((p[1]-p[0])*.0025,p[2],places=9)
                    ok=all(abs(p[2])<=.30 and abs(p[3])<=.02 and abs(p[4])<=.10 for p in (a,b))
                    self.assertEqual(ok,passed)
                    if k.startswith("2"):
                        self.assertTrue(ok)
                    if abs(coarse[2])>.10:
                        self.assertEqual(i,1)
                        self.assertTrue(supported and ok)
                        self.assertAlmostEqual(coarse[0],.10)
                        self.assertLess(abs(terms[0]),.0029)
                        self.assertGreaterEqual(terms[1]/coarse[2],.90)
                        count+=1
                    else:
                        self.assertIsNone(supported)
        self.assertEqual(count,8)
