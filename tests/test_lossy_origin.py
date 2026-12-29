"""Regression checks for the registered transverse-grid study."""
import gzip
import itertools
import json
import unittest

import numpy as np

from scripts import measure_lossy_origin as design
from scripts import reduce_lossy_origin as review
from scripts import replay_lossy_origins as offline


class OriginTests(unittest.TestCase):
    def test_design_has_disjoint_stages_and_controls(self):
        stages = list(design.stages())
        self.assertEqual(len(set(s.name for s in stages)), 84)
        self.assertEqual(sum(s.replay for s in stages), 8)
        self.assertEqual(sum(bool(s.delta) for s in stages), 4)
        self.assertEqual(sum(s.span == 5. for s in stages), 8)
        for r, axis in itertools.product((40, 80), (0, 1)):
            levels = {s.origin[axis] for s in stages if s.res == r}
            self.assertEqual(levels, {0., .25, .5})

    def test_uneven_grid_translation_preserves_area_and_pml(self):
        original = np.linspace(-1.5, 1.5, 121)
        for q in (0., .25, .5):
            axis = design.shifted(original, 40, q)
            np.testing.assert_array_equal(axis[:17], original[:17])
            np.testing.assert_array_equal(axis[-17:], original[-17:])
            inside = abs(original) <= .65
            np.testing.assert_allclose(axis[inside], original[inside] + q/40, rtol=0, atol=1e-15)
            for middle in (True, False):
                f, widths = review.fraction(axis, .11, middle)
                self.assertTrue(np.all((f >= 0) & (f <= 1)))
                self.assertAlmostEqual(widths@f, .22)
        with self.assertRaises(ValueError):
            design.shifted(original, 80, .25)

    def test_failed_identity_blocks_attenuation_and_derivative(self):
        indices = {0.: 1.8-1e-7j, .001: 1.8+.0006j}
        refs = {(r, k): (indices[k], 1, {}) for r in (40, 80) for k in design.K}
        raw = {s: (indices[s.k], 1, {}) for s in design.stages()}
        bad = design.Stage(80, design.HALF, "fractional", .001)
        raw[bad] = indices[.001], 0, {}
        result = review.evaluate(raw, refs, refs, lambda a, b: 1. if a == b else .94)
        disabled = [c for c in result["cases"] if c["increment_per_um"] is None]
        self.assertEqual(len(disabled), 1)
        self.assertFalse(disabled[0]["identity"])
        self.assertIsNone(disabled[0]["vs_native"]["loss"]["passed"])
        self.assertIsNone(result["mesh"][-1]["loss"]["passed"])
        self.assertIsNone(result["truncation"][-1]["background_decreased"])
        self.assertIsNone(result["derivative"][-1]["predicted_per_um"])
        self.assertEqual(sum(not c["identity"] for c in result["origins"]), 8)

    def test_vertical_mesh_and_unseen_pairs(self):
        from scripts import measure_lossy_vertical as vertical
        self.assertEqual(len(list(vertical.stages())), 44)
        self.assertTrue(set(vertical.HELD).isdisjoint(design.ORIGINS))
        axis = np.array([-1., -.65, -.1, 0., .1, .65, 1.])
        refined = vertical.bisect(axis)
        np.testing.assert_allclose(refined, [-1., -.65, -.375, -.1, -.05, 0., .05, .1, .375, .65, 1.])
        with self.assertRaises(ValueError):
            vertical.bisect(axis[2:])
        raw = {s: (1.8+s.k*1j, 1, {}) for s in vertical.stages()}
        refs = {(s.res, s.k): row for s, row in raw.items()}
        result = review.evaluate(raw, refs, refs, lambda a, b: 1., vertical)
        self.assertEqual(len(result["mesh"]), 11)
        self.assertEqual(len(result["origins"]), 110)
        self.assertFalse(result["derivative"] or result["truncation"])
        self.assertTrue(all(c["loss"]["passed"] for c in result["origins"]))

    def test_replay_registered_measurements(self):
        with gzip.open(offline.BASE/"vector-lossy-origin.json.gz") as stream:
            report = json.load(stream)
        self.assertEqual(offline.replay(report, "origin"), (84, 40, 166))
        self.assertEqual(report["overlap_checks"], 630)
        bad = [c for c in report["origins"] if c["arm"] == "fractional"
               and not all(q["passed"] for q in c["index"])]
        self.assertEqual([c["res"] for c in bad], [40, 40])
        self.assertTrue(all(c["loss"]["passed"] for c in bad))
        self.assertTrue(all(c["background_decreased"] for c in report["truncation"]))
        self.assertTrue(all(c["comparison"]["passed"] for c in report["derivative"]))
        self.assertTrue(all(c["signed_leakage_per_um"] < 0 for c in report["cases"]
                            if c["arm"] == "fractional"))
        self.assertTrue(all(c["loss"]["passed"] == (c["arm"] == "fractional") for c in report["mesh"]))
        bad[0]["index"][0]["passed"] = True
        with self.assertRaises(ValueError):
            offline.replay(report, "origin")

    def test_changed_anchor_or_missing_origin_stops_replay(self):
        with gzip.open(offline.BASE/"vector-lossy-origin.json.gz") as stream:
            report = json.load(stream)
        report["cases"][0]["overlaps"][0][0] = .7
        with self.assertRaises(ValueError):
            offline.replay(report, "origin")
        with gzip.open(offline.BASE/"vector-lossy-origin.json.gz") as stream:
            report = json.load(stream)
        report["origins"].pop()
        with self.assertRaises(ValueError):
            offline.replay(report, "origin")

    def test_vertical_control_passes_unseen_offsets_and_keeps_signed_background(self):
        with gzip.open(offline.BASE/"vector-lossy-vertical.json.gz") as stream:
            report = json.load(stream)
        self.assertEqual(offline.replay(report, "vertical"), (44, 22, 121))
        self.assertEqual(report["overlap_checks"], 396)
        self.assertEqual(sum(c["held_out"] for c in report["cases"]), 4)
        for c in report["cases"]:
            self.assertGreaterEqual(c["min_overlap"], .95)
            self.assertLess(c["signed_leakage_per_um"], 0.)
        controls = [c["vs_native"] for c in report["cases"]]
        for c in controls + report["mesh"] + report["origins"]:
            self.assertTrue(c["identity"] and c["loss"]["passed"])
            self.assertTrue(all(q["passed"] for q in c["index"]))
        report["cases"][0]["held_out"] = True
        with self.assertRaises(ValueError):
            offline.replay(report, "vertical")
