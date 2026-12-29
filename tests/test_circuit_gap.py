import gzip
import json
from pathlib import Path
import unittest

import numpy as np

from scripts.measure_bend_xy import blocks
from scripts.review_bend_xy import project
from scripts.review_short_coupler import values


def receipt(name):
    with gzip.open(Path("docs/verification")/f"circuit-{name}.json.gz") as src:
        return json.load(src)


class GapTests(unittest.TestCase):
    def test_component_ranges_and_parity_order(self):
        layout=np.zeros((2,5,3))
        layout[0,1,0]=2
        layout[1,0,1]=4
        self.assertEqual(list(blocks(layout,6)),[((1,0),slice(0,2)),((0,1),slice(2,6))])
        with self.assertRaises(ValueError):
            list(blocks(layout,7))
        np.testing.assert_array_equal(project([0,0,1j,2]),[1j,2,2+1j,2-1j])

    def test_absolute_residuals_and_control_are_distinct(self):
        gap=receipt("gap-phase")
        for run in gap["runs"].values():
            self.assertTrue(run["control"]["ok"])
            self.assertLess(run["maximum_residual"],1e-8)
            rows=[row for band in run["bands"] for row in band["rows"]]
            self.assertEqual(len(rows),12)
            for row in rows:
                self.assertLess(abs(row["fdtdx_straight"]),.12)
                self.assertLess(abs(row["meep_straight"]),.12)
                self.assertGreater(abs(row["residual"]),.12)
                self.assertEqual(row["status"],"fail")

    def test_held_out_amplitudes(self):
        runs=receipt("junction-results")["runs"]
        predictions=receipt("junction-prediction")["models"]
        for m,run in runs.items():
            x=values(run["projection"]["measured"])
            y=values([c["predicted"] for c in predictions[m]["channels"]])
            strong=(abs(x)**2>.02)&(abs(y)**2>.02)
            self.assertLessEqual(np.max(abs(abs(x)**2-abs(y)**2)),.035)
            self.assertLessEqual(np.max(abs((x-y)[~strong])),.04)
            self.assertLessEqual(np.max(abs(x-y)),.06)
            self.assertLessEqual(np.max(abs(np.angle(y[strong]/x[strong]))),.12)

    def test_treatment_changes_transmission_and_predicts_shift(self):
        d=receipt("bend-xy")
        self.assertLessEqual(d["maximum_null_error"],1e-6)
        self.assertTrue(d["null"]["qualified"] and d["cut"]["qualified"])
        self.assertEqual([x["status"] for x in d["paired"]],["pass","pass","fail","fail"]*3)
        self.assertEqual(len(d["phase"]),12)
        for t in d["phase"]:
            self.assertAlmostEqual(t["error"],t["shift"]-t["target"])
            self.assertLessEqual(abs(t["error"]),.12)

    def test_finer_mesh_refutes_sufficiency_both_ways(self):
        d=receipt("bend-r20")
        self.assertEqual(d["mirror"],["p"*12]*2)
        self.assertEqual([r[-1] for r in d["phase"]],[False]*24)
        self.assertTrue(all(r[2]<0 and r[3]<-.12 for r in d["phase"]))
