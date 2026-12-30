import unittest
from pathlib import Path
import tempfile

import numpy as np

from scripts import review_dense_guides as study


class DenseGuideTests(unittest.TestCase):
    def test_off_grid_interpolation_and_cartesian_order(self):
        # A trilinear polynomial has an exact interpolant, including all cross terms.
        xyz = [np.arange(-.37, 3., .17), np.array([-.5, -.1, .1, .5]), np.array([-.3, .3])]
        z, y, x = np.meshgrid(*xyz[::-1], indexing="ij")
        field = x - 1.25 + 2*y - .6*z + x*y + x*z + y*z + x*y*z
        values = study.profile(xyz, field)
        np.testing.assert_allclose(values, np.linspace(-1.25,1.25,101), atol=1e-14)
        for bad in (field.T, field[:,:,:-1], field*np.nan):
            with self.assertRaises(ValueError):
                study.profile(xyz, bad)

    def test_cannot_hide_phase_or_amplitude_failure(self):
        fine = np.linspace(-1., 2., 101)
        self.assertTrue(study.relative(.98*fine, fine)["passed"])
        sign = study.relative(-fine, fine)
        self.assertEqual(sign["trace"], 2.)
        self.assertEqual(sign["mean_square"], 0.)
        self.assertFalse(sign["passed"])
        amp = study.relative(fine*1.04, fine)
        self.assertLess(amp["trace"], .05)
        self.assertAlmostEqual(amp["mean_square"], .0816)
        self.assertFalse(amp["passed"])
        for bad in (np.zeros_like(fine), fine[:-1], fine*np.nan):
            with self.assertRaises(ValueError):
                study.relative(fine, bad)

    def test_no_silent_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"result.json.gz"
            study.save(path, {"passed":False})
            original = path.read_bytes()
            study.save(path, {"passed":False})
            with self.assertRaises(ValueError):
                study.save(path, {"passed":True})
            self.assertEqual(path.read_bytes(), original)
