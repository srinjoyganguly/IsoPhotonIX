"""Longitudinal redistribution, registration and signed acceptance checks."""
import gzip
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import metric_split as split, review_metric_split as review
from scripts.split_taper.scripts import metric_physical_study as registry


class SplitGrid(unittest.TestCase):
    def test_same_outer_edges_and_rounding_from_integrated_error(self):
        x = np.linspace(-50, -12, 951)
        y = split.refine(x)
        start = 25
        length = 36*(40**2-35**2)/(40**2-30**2)
        end = np.argmin(abs(x-(-49+length)))
        np.testing.assert_array_equal(y[:start+1], x[:start+1])
        np.testing.assert_array_equal(y[-(len(x)-end):], x[end:])
        self.assertAlmostEqual(np.median(np.diff(y[start:start+600])), .030, places=4)
        self.assertLess(max(abs(np.diff(np.log(np.diff(y))))), np.log(1.15))
        self.assertGreater(len(y), len(split.control.refine(x)))
        with self.assertRaises(ValueError):
            split.refine(x[::2])

    def test_only_one_trial_dispatches(self):
        self.assertIs(registry.module("taper-split"), split)
        self.assertEqual(registry.arguments(split.STUDY), ["--etch-z", split.STUDY])
        for k in (split.control.STUDY, None):
            with self.assertRaises(ValueError):
                registry.module(k)
        with self.assertRaises(ValueError):
            registry.mesh_x([], {}, 30, split.STUDY)
        x = np.arange(4.)
        self.assertIs(registry.mesh_x(x, {}, 40, split.STUDY), x)

    def setUp(self):
        data = json.loads(gzip.decompress(split.PROTOCOL.with_name("finite-fiber-axial35.json.gz").read_bytes()))
        self.before = data["held_out"]
        self.c = review.check.compare(self.before, self.before, self.before["power"], [0.]*5)

    def score(self):
        return review.assess(self.before, self.before, self.c)

    def test_missing_contrast_and_above_floor_phase(self):
        self.assertTrue(self.score()["all_five"])
        req = self.score()["return_phase_required"]
        self.assertEqual(req, [True]*4+[False])
        r = self.c["direct"]["weak_return"]
        r["phase_available"][1] = False
        self.assertFalse(self.score()["together"][1])
        r["phase_available"][4] = True
        with self.assertRaises(ValueError):
            self.score()

    def test_unaltered_raw_decisions(self):
        self.c["common_20nm"]["phase_delta_rad"][2] = -.100001
        self.c["direct"]["power_delta_pp"][4] = 1.000001
        self.c["direct"]["prediction"]["residual_rad"][1] = None
        self.c["direct"]["weak_return"]["amplitude_available"][0] = False
        self.assertEqual(self.score()["together"], [False,False,False,True,False])
        self.c["direct"]["power_pass"] = [True] * 4
        with self.assertRaises(ValueError):
            self.score()

    def test_pins_and_complex_inconsistency(self):
        self.assertEqual(review.sha(split.FORECAST), review.job.FORECAST)
        pred = json.loads(split.FORECAST.read_bytes())
        self.assertEqual(pred["protocol"], review.sha(split.PROTOCOL))
        self.assertEqual(pred["code"], review.sha(Path(split.__file__)))
        self.assertLess(max(abs(np.array(pred["split_minus_35"]))), .05)
        self.c["direct"]["complex_return_delta_magnitude"][4] = .00001
        with self.assertRaises(AssertionError):
            self.score()
