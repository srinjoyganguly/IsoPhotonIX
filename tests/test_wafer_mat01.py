import gzip
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np
from scripts import wafer_mat01 as m


class RacetrackYield(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy extraction")
    def test_dip(self):
        v = np.zeros(1201)
        for i in (100, 350, 600, 850, 1100):
            v[i-1:i+2] = [-1, -3, -1]
        v[360] = -3
        v[599] = -.99
        v[850] = -2.99
        self.assertEqual(m.dips(v), [-500, 500])
        v[100] = np.nan
        with self.assertRaises(ValueError):
            m.dips(v)

    def test_choices(self):
        row = {d: [[-370], [-370]] for d in m.DEVICES}
        row[399] = [[400, -400], [-400]]
        row[401] = [[-369], [-370]]
        row[402] = [[-370], []]
        self.assertEqual(m.targets([row], 399)[0, :4].tolist(), [True, True, False, False])
        self.assertFalse(m.targets([row], 402).any())
        self.assertFalse(m.targets([row], None).any())

    def test_holdout(self):
        raw = json.loads(gzip.decompress((m.DOC/"wafer-mat01.json.gz").read_bytes()))
        self.assertEqual(sha256(Path(m.__file__).read_bytes()).hexdigest(), raw["code"])
        self.assertEqual(raw["choice"], m.CHOICE)
        rows = raw["rows"]["held"]
        self.assertEqual([rows[k]["count"] for k in (*m.CHOICE, "fixed")], [12,12,11,1])
        self.assertAlmostEqual(m.wilson(12, 18), rows["joint"]["lower"])
        self.assertLess(m.wilson(18, 18), .98)
        self.assertEqual(raw["changes"], [0, 1, 0])

    def test_audit(self):
        from scripts import audit_wafer_mat01 as a
        review = json.loads(gzip.decompress((m.DOC/"wafer-mat01-audit.json.gz").read_bytes()))
        self.assertEqual(sha256(Path(a.__file__).read_bytes()).hexdigest(), review["code"])
        self.assertEqual(review["centres"], review["masked_choices"])
        self.assertEqual(review["centres"], m.CHOICE)
        self.assertEqual(review["repeats"], [[44,0,0],[61,1,1],[61,0,0]])
        for row in review["rows"].values():
            for arm in row.values():
                self.assertEqual(arm["extractors"], [arm["masked"]]*2)
        p = review["pdf"]
        self.assertEqual((p["n"],p["failed"]), (2321,[]))
        self.assertTrue(np.all(np.less_equal(p["maxima"], [1e-6,1e-5])))
        self.assertEqual(len(p["flagged"]), 19)
        self.assertEqual(sum(v[4] for v in p["flagged"]), 13114)
