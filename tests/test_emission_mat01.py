from decimal import Decimal as D, localcontext
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase

from scripts import emission_mat01 as m


class Emission(TestCase):
    def test_signed_and_closed_channels(self):
        # Synthetic sample on both sides of a negative transverse emission weight.
        for theta in (.014, .024):
            values = [1., 90., .06, 7., theta, 1.91, 1.1]
            p = [D(str(x)) for x in values]
            for nm in (810, 1050, 1100, 1200):
                with localcontext() as ctx:
                    ctx.prec = 60
                    a, b = [m.direct(nm, p, s) for s in (-1, 1)]
                self.assertGreaterEqual(b, a)
                self.assertEqual(b == 0, nm == 1200)
                lo, hi = m.bounds(nm, [(v*.99, v*1.01) for v in values], -1)
                self.assertTrue(lo <= a <= hi)

    def test_both_sources(self):
        r = json.loads(gzip.decompress((m.DOC/"emission-mat01.json.gz").read_bytes()))
        self.assertEqual(r["generator"], sha256(Path(m.__file__).read_bytes()).hexdigest())
        self.assertEqual(r["plan"], m.AMENDMENT)
        self.assertLess(r["cutoff_bound_nm"], 1180)
        for year in ("2014", "2015"):
            plus, minus = r[year+"+"], r[year+"-"]
            i = (950-plus["start_nm"])//10
            self.assertEqual(minus["overlap"][i:i+6], "------")
            self.assertGreater(minus["min_gap"], .17)
            self.assertEqual(plus["two"][i:i+6].count("+"), 3)
            for row in (minus, plus):
                self.assertEqual(row["zero"][-3:], "+++")
                self.assertEqual(row["relative"][-3:], "...")
