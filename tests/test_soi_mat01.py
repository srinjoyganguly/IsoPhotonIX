import gzip
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import soi_mat01 as m


class SoiTransfer(unittest.TestCase):
    def test_forecasts_and_decisions(self):
        r = json.loads(gzip.decompress((m.DOC/"soi-mat01.json.gz").read_bytes()))
        self.assertEqual(r["generator"], m.digest(Path(m.__file__)))
        plan = json.loads(m.checked(m.DOC/"soi-mat01-protocol.json", r["plan"]))
        grid = np.array(sum((r[k]["nm"] for k in ("short", "common", "long")), []))
        self.assertEqual(m.bind(m.forecast(plan, np.round(grid/1000, 7))), m.FORECAST)
        self.assertEqual(r["forecast"], m.FORECAST)
        self.assertEqual(r["common"]["S_fit"]["k"], "--------")
        self.assertEqual(r["common"]["J_fit"]["k"], "++++++++")
        self.assertEqual(r["common"]["J_fit"]["joint"], "++++++--")
        self.assertEqual(r["anchors"]["J_fit"]["wavelength"]["joint"], "++")
        self.assertEqual(r["anchors"]["J_fit"]["above"]["joint"], "+-")
        for name in ("fixed", "refined", "linear"):
            self.assertEqual(r["local"][name]["joint_count"], 6)

    def test_separate_errors_and_floor(self):
        a = np.array([[4., .0001], [4., .001], [4., .02], [4., 0.]])
        b = np.array([[4., 0.], [4., .0008], [4., .019], [4.02, 0.]])
        r = m.score(a, b)
        self.assertEqual((r["n"], r["k"], r["relative"], r["joint"]),
                         ("+++-", "++-+", ".-+.", "+---"))
        for bad in [np.nan, np.inf, -1.]:
            b[0, 1] = bad
            with self.assertRaises(ValueError):
                m.score(a, b)

    def test_no_extension(self):
        x = np.array([.790, .810])
        with self.assertRaises(ValueError):
            m.interpolate(x, np.ones((2, 2)), m.ANCHORS)
