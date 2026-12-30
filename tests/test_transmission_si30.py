"""Offline regressions with synthetic inputs and the derived transfer receipt."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import unittest

from scripts import score_transmission_si30 as s
from scripts.score_transmission_si30 import D


class Transmission(unittest.TestCase):
    def test_exact_thresholds(self):
        for nm in s.fixed.NM:
            for sign in (1, -1):
                t = D(".005")
                self.assertEqual(s.gate(nm, t+sign*s.ABS, t), (True, True))
                self.assertEqual(s.gate(nm, t+sign*D(".000501"), t), (False, True))
                t = D(".002")
                self.assertEqual(s.gate(nm, t*(1+sign*s.REL), t), (True, True))
                self.assertEqual(s.gate(nm, t*(1+sign*D(".151")), t), (True, False))

    def test_intervals(self):
        for p, t in ((".0054", ".005"), (".002", ".0023"), (".007", ".003")):
            v = D(p), D(t), D(".00025"), D(".0002")
            self.assertEqual(all(s.gate(810, *v, some=True)), p != ".007")
            self.assertFalse(all(s.gate(810, *v)))
        with self.assertRaises(ValueError):
            s.gate(810, D(".005"), D(".002"), 0, D(".0019"))

    def test_rounding(self):
        self.assertEqual(s.half(D("1.20E3")), 5)
        with self.assertRaises(ValueError):
            s.observations(b"nm,alpha_cm_inverse,k\n810,1.20E3,0.005\n")
        rows = "nm,alpha_cm_inverse,k\n"+"".join(f"{w},1.00E3,0.300\n" for w in s.fixed.NM)
        self.assertEqual(s.observations(rows.encode())[1], list(s.fixed.NM))

    def test_decay(self):
        p = D(".003")
        self.assertEqual(s.maximum(p, p), 0)
        for a, b in ((p, 2*p), (2*p, p)):
            x, check = s.verify_maximum(810, a, b)
            self.assertAlmostEqual(float(x), .25, places=14)
            self.assertLess(check, 1e-12)

    def test_receipt(self):
        d = json.loads(gzip.decompress((s.fixed.DOC/"transmission-si30.json.gz").read_bytes()))
        self.assertEqual(d["script"], sha256(Path(s.__file__).read_bytes()).hexdigest())
        self.assertEqual(d["transcript"], s.TARGET)
        self.assertTrue(d["power_check_passed"] and d["internally_consistent"])
        self.assertEqual(d["checked_maxima"], 80)
        passes = {k: v["passes"] for k, v in d["by_source"].items()}
        self.assertEqual(passes["S_fit"]["endpoints"], list(s.fixed.NM[6:]))
        self.assertEqual(set(s.fixed.NM)-set(passes["J"]["overlap"]), {810, 830})
        self.assertFalse(passes["S"]["full"] or passes["W"]["full"])
        for model, series in d["both_transmission_series"].items():
            for nm, row in series.items():
                self.assertEqual(row["endpoints"], model == "S_fit" and nm != "800")
                self.assertLessEqual(row["transmission_power"], row["all_four_power"])
