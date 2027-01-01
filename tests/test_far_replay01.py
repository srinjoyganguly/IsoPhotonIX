"""Replay the withheld contrasts directly from the public complex coefficients."""
import cmath
import gzip
import hashlib
import json
import math
from pathlib import Path
import unittest


HERE = Path(__file__).resolve().parents[1]/"docs/verification"


def column(row):
    return [complex(x, y) for x, y in zip(row["real"], row["imag"], strict=True)]


class FarReplay(unittest.TestCase):
    def test_all_four_mesh_rules(self):
        raw = (HERE/"taper-far01.json").read_bytes()
        fixed = json.loads(raw)
        score = json.loads(gzip.decompress((HERE/"taper-far01-score.json.gz").read_bytes()))
        self.assertEqual(hashlib.sha256(raw).hexdigest(), score["forecast"])
        self.assertEqual(fixed["plan"], score["plan"])
        models = fixed["models"]
        phase = fixed["phase"]
        # The ratio of two chords has a signed sine form. This uses only the
        # two endpoints, not the withheld spectrum or any partial history.
        for count, key in enumerate(("one_way", "two_pass"), 1):
            for a,b,end,probe,value in zip(column(models["unchanged_40"]),
                    column(models["unchanged_30"]), phase["30"], phase["far"],
                    column(models[key]), strict=True):
                x, y = count*end/2, count*probe/2
                ratio = cmath.rect(math.sin(y)/math.sin(x), y-x)
                self.assertLess(abs((1-ratio)*a + ratio*b - value), 1e-13)
        measured = column(score["far"]["spectrum"]["s11"])
        decisions = score["reflection"]
        self.assertEqual(decisions["eligible"], [True]*5)
        self.assertEqual(set(models), set(decisions["models"]))
        for name, prediction in models.items():
            distances = [abs(a-b) for a,b in zip(measured, column(prediction), strict=True)]
            report = decisions["models"][name]
            self.assertAlmostEqual(math.hypot(*distances)/math.sqrt(5), report["rms"], places=12)
            self.assertEqual([x<=.005 for x in distances], report["passed"])
        self.assertTrue(all(decisions["models"]["two_pass"]["passed"]))
        self.assertFalse(decisions["supported"])
        for cut in ("1080", "1200", "1320"):
            self.assertEqual(decisions["models"]["late_"+cut]["passed"], [True,False,True,True,True])
        self.assertEqual(score["decisions"]["split"]["together"], [False,False,False,True,True])
        self.assertEqual(score["decisions"]["35"]["together"], [False]*5)
        self.assertEqual(score["far"]["vendor"]["throughout"], [False,True,False,True,True])

    def test_all_signed_windows_accounted_for(self):
        score = json.loads(gzip.decompress((HERE/"taper-far01-score.json.gz").read_bytes()))
        seen = set()
        for role, count, steps in [("reference",3,16667),("device",19,70000)]:
            endpoint = 0
            run = score["clocks"][role]
            self.assertEqual(len(run["windows"]),count)
            for start,end,digest,uid in run["windows"]:
                self.assertEqual(start, endpoint)
                self.assertGreater(end,start)
                self.assertRegex(digest, "^[0-9a-f]{64}$")
                self.assertTrue(uid)
                self.assertNotIn(uid,seen)
                seen.add(uid)
                endpoint = end
            self.assertEqual((endpoint,run["steps"]),(steps,steps))
