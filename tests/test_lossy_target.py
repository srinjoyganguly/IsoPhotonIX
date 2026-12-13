"""Regression checks for the local single-target guide experiments."""
import gzip
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from scripts import reduce_lossy_target as loss

with patch.dict(sys.modules, {"reduce_lossy_target": loss}):
    from scripts.check_lossy_interface import fractions


def report(name):
    base = Path(__file__).resolve().parents[1]/"docs"/"verification"
    with gzip.open(base/f"vector-lossy-{name}.json.gz") as stream:
        return json.load(stream)


class LossyTargetTest(unittest.TestCase):
    def test_gauge_and_relative_sign(self):
        field = np.ones((4, 3, 5), complex)
        other = field*1j
        other[2:] *= .01
        self.assertAlmostEqual(loss.balanced(field, other), 1.)
        other[2:] *= -1
        self.assertAlmostEqual(loss.balanced(field, other), 0.)
        with self.assertRaises(ValueError):
            loss.balanced(field, other*0)

    def test_rejection_and_negative_background(self):
        pair = [2.-.0001j, 2.+.0009j]
        self.assertAlmostEqual(loss.power_loss(pair), .002*loss.K0)
        self.assertTrue(loss.identity([.95, 1.]))
        self.assertFalse(loss.identity([.94999, 1.]))
        self.assertFalse(loss.identity([.99, np.nan]))
        self.assertIsNone(loss.contrast(pair, pair, False, .05)["loss"]["passed"])
        self.assertIsNone(loss.perturbation(1.999, 2.001, pair, False)["predicted_per_um"])
        self.assertTrue(loss.perturbation(1.999, 2.001, pair, True)["comparison"]["passed"])
        self.assertFalse(loss.difference(1.04, 1., True, .03)["passed"])

    def test_nonuniform_yee_dual_area(self):
        edges = np.array([-1., -.11, -.05, 0., .05, .11, 1.])
        centers = (edges[1:]+edges[:-1])/2
        for half, coords in ((True, centers), (False, edges[:-1])):
            f, width = fractions(edges, coords, half, .11)
            self.assertAlmostEqual(f@width, .22)
        with self.assertRaises(ValueError):
            fractions(edges, centers, False, .11)

    def test_registered_matrix_and_rejected_controls(self):
        data = report("target")
        obs = data["observations"]
        self.assertEqual(len({r["job_id"] for r in obs if not r["replay"]}), 14)
        nominal = {(m["target"], m["span_um"], m["k"]) for m in obs
                   if m["res"] == 80 and m["delta_real_core"] == 0}
        self.assertEqual(nominal, {(t, w, k) for t in (1.7, 1.8, 1.9)
                                   for w in (3., 5.) for k in (0., .001)})
        for old in data["rejected_four_mode"]:
            self.assertLess(old["bound"], .95)
            self.assertIsNone(old["loss_per_um"])
        self.assertEqual([c["loss"]["passed"] for c in data["contrasts"]], [False]+[True]*7)
        for row in data["responses"]:
            self.assertTrue(row["identity"])
            self.assertFalse(row["vs_native"]["loss"]["passed"])

    def test_tensor_receipts(self):
        data = report("interface")
        self.assertEqual(len(data["cases"]), 4)
        for case in data["cases"]:
            stages = case["stages"]
            self.assertEqual([s["config"]["k"] for s in stages], [0., .001])
            for stage in stages:
                for audit in stage["tensor_audit"].values():
                    self.assertLessEqual(audit["sample_error"], 2e-5)
                    self.assertAlmostEqual(audit["area_um2"], .11, places=12)
            increment = 4*np.pi/1.55*(stages[1]["n_eff"][1]-stages[0]["n_eff"][1])
            if case["identity"]:
                self.assertAlmostEqual(increment, case["increment_per_um"])
            else:
                self.assertIsNone(case["increment_per_um"])
            if case["arm"] == "binary":
                self.assertTrue(case["binary_replay_pass"])
                self.assertFalse(case["vs_native"]["loss"]["passed"])
            else:
                self.assertTrue(case["identity"])
                self.assertTrue(case["vs_native"]["loss"]["passed"])
                self.assertTrue(all(q["passed"] for q in case["vs_native"]["index"]))
                self.assertLess(case["signed_leakage_per_um"], 0.)
        self.assertTrue(data["fractional_agreement_with_valid_control"])
        self.assertFalse(data["mesh"]["binary"]["loss"]["passed"])
        self.assertTrue(data["mesh"]["fractional"]["loss"]["passed"])
