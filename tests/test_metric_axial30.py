import unittest

import numpy as np

from scripts import metric_axial30 as trial, metric_physical_study as studies
from scripts.finite_grating_metric_grid import mesh


class TaperAxial(unittest.TestCase):
    def test_phase_forecast_is_circular_and_does_not_fill_missing_data(self):
        from scripts.review_metric_axial30 import score
        forecast = [-np.pi+.01, -1., 0., 0., 0.]
        actual = [np.pi-.01, -1.12, None, .10, -.1001]
        enabled = [True,True,False,True,True]
        result = score(forecast,actual,enabled)
        self.assertEqual(result["passed"],[True,False,False,True,False])
        self.assertAlmostEqual(result["residual_rad"][0],-.02)
        self.assertIsNone(result["residual_rad"][2])
        self.assertEqual(result["available"],enabled)
        for observed, mask in (([.1],[False]),([None],[True]),([float("nan")],[True]),([],[True])):
            with self.assertRaises(ValueError):
                score([.1],observed,mask)

    def test_fixed_planes_and_graded_pitch(self):
        self.assertIs(studies.module(trial.STUDY), trial)
        x = mesh(20, "tidy3d")[0]
        old = trial.parent.taper_grid(x)
        new = studies.mesh_x(x, {}, 20, trial.STUDY)
        a, b = [np.argmin(abs(old-v)) for v in (-49., -13.)]
        self.assertEqual(len(new), 2111)
        np.testing.assert_array_equal(new[:a+1], old[:a+1])
        np.testing.assert_array_equal(new[b-len(old):], old[b:])
        pitch = np.diff(new[a:b-len(old)+1])
        self.assertTrue(np.all(pitch > .0299))
        self.assertLessEqual(max(pitch[5:-5]), .0300001)
        self.assertLess(max(pitch), .04)
        self.assertAlmostEqual(sum(pitch), old[b]-old[a], places=10)
        with self.assertRaises(ValueError):
            trial.refine(new)
        with self.assertRaises(ValueError):
            trial.refine(np.delete(old, a+2))
