"""Protect native receiver geometry, duration gating, and delay direction discrimination."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.check_metric_terminal_geometry import compare
from scripts.measure_metric_delayed_return import clipped_widths, intervals
from scripts.metric_terminal_control import MinimumDuration, physical_grid
from scripts.reduce_metric_terminal_control import lag_sweep


class TerminalControls(unittest.TestCase):
    def test_exact_grid_and_original_silicon(self):
        r = compare(40)
        self.assertEqual(r["extension_um"], 6.)
        self.assertEqual(r["added_x_cells"], 65)
        self.assertEqual(r["all_common_inverse_epsilon_values_bitwise_equal"], 17733870)
        self.assertEqual(r["original_translated_PML_cell_max_abs_difference_um"], 0.)
        with self.assertRaises(ValueError):
            physical_grid(np.arange(10.), 0.65, "lead-6um")

    def test_duration_requires_registered_time_and_physical_gates(self):
        inner = SimpleNamespace(evaluate=lambda c: {"qualified": c.manifest["physics"]})
        observer = MinimumDuration(inner, 1e-15)
        for end, physics, expected in ((2999, True, False),(3001, False, False),(3001, True, True)):
            self.assertEqual(observer.evaluate(SimpleNamespace(manifest={"end":end,"physics":physics}))["qualified"], expected)

    def test_known_shift_and_unshifted_negative(self):
        mid = np.arange(390.,3091.,60)
        pulse = np.full(mid.size,1.e-4)
        pulse[(mid>=1770)&(mid<=2010)] = [.0006,.0016,.0038,.0007,.0011]
        shift = np.full(mid.size,1.e-4)
        shift[3:] = pulse[:-3]
        positive = lag_sweep(mid,pulse,shift)
        negative = lag_sweep(mid,pulse,pulse)
        self.assertEqual(positive["best_lag_fs"], 180)
        self.assertTrue(positive["predicted_positive_delay_qualified"])
        self.assertEqual(negative["best_lag_fs"], 0)
        self.assertFalse(negative["predicted_positive_delay_qualified"])
        self.assertFalse(lag_sweep(mid,pulse,np.full(mid.size,1.e-4))["resolves_an_interior_lag"])
        ambiguous = np.full(mid.size,1.e-4)
        ambiguous[(mid>=1770)&(mid<=1950)] = [.0018,.0006,.0038,.0012]
        # Two similar pulses allow a competing correlation within 0.05, even when the
        # mathematical shift maximizing correlation is known exactly.
        uncertain = lag_sweep(mid,ambiguous,np.r_[ambiguous[:3],ambiguous[:-3]])
        self.assertEqual(uncertain["best_lag_fs"], 180)
        self.assertFalse(uncertain["resolves_an_interior_lag"])

    def test_interval_normalization_and_coordinate_area(self):
        t=np.array([0.,120.,180.,300.])
        a=np.broadcast_to(1j*t[:,None]/120,(4,5))
        np.testing.assert_allclose(intervals({"real":a.real,"imag":a.imag},t),1.)
        self.assertAlmostEqual(clipped_widths([0,.1,.3,.4,.7],.1,.5).sum(),.4)
