"""Single-axis geometry, physical time and isolation tests for the straight grating."""
import argparse
import math
import unittest

import numpy as np

from scripts.check_metric_etch import read
from scripts.finite_grating_metric_grid import mesh
from scripts.finite_metric_admission import protocol
from scripts.metric_etch_refinement import CONTROL, DT, END_FS, FixedHorizon, PROTOCOL, REFINED, courant, vertical
from scripts.metric_observation_plane import center_observation
from scripts.metric_physical_study import TAPER, arguments, cli, mesh_x


class EtchGrid(unittest.TestCase):
    def test_only_etch_band_resampled(self):
        x, y, z = mesh(20)
        expected = mesh_x(x, {}, 20, TAPER)
        z0, _ = center_observation(z)
        for case, layers in ((CONTROL, 8), (REFINED, 10)):
            np.testing.assert_array_equal(mesh_x(x, {}, 20, case), expected)
            changed, _ = center_observation(vertical(z, case))
            self.assertEqual((len(expected)-1)*(len(y)//2)*(len(changed)-1), 20493276 if layers == 8 else 20826500)
            np.testing.assert_array_equal(changed[changed <= .1], z0[z0 <= .1])
            np.testing.assert_array_equal(changed[changed >= .26], z0[z0 >= .26])
            dz = np.diff(changed[(changed >= .1) & (changed <= .26)])
            np.testing.assert_allclose(dz, np.full(layers, .16/layers), atol=1e-14, rtol=0)
        with self.assertRaises(ValueError):
            vertical(vertical(z, REFINED), REFINED)

    def test_registered_dispatch_and_memory_boundary(self):
        parser = argparse.ArgumentParser()
        cli(parser)
        x, _, _ = mesh(40)
        for case in (CONTROL, REFINED):
            self.assertEqual(parser.parse_args(arguments(case)).physical_study, case)
            self.assertEqual(protocol("tidy3d", case), PROTOCOL)
            np.testing.assert_array_equal(mesh_x(x, {}, 40, case), x)
            with self.assertRaises(ValueError):
                protocol("lumerical", case)

    def test_common_time_step_never_exceeds_grid_limit(self):
        class Grid:
            def __init__(self, limit):
                self.limit = limit

            def cfl_time_step(self, factor):
                return factor / self.limit

        self.assertEqual(read(PROTOCOL)["time_step_s"], DT)
        x, y, z = mesh(20)
        x = mesh_x(x, {}, 20, TAPER)
        z, _ = center_observation(z)
        for layers in (8, 9, 10):
            zz = z if layers == 8 else np.r_[z[:65], np.linspace(.1, .26, layers+1), z[74:]]
            # Use realized float32 edge coordinates, as in the registered CUDA grid.
            steps = [float(np.diff(np.asarray(a*1e-6, dtype=np.float32)).min()) for a in (x, y, zz)]
            bound = 299792458 * math.sqrt(sum(1/(step**2) for step in steps))
            self.assertEqual(3.964728699724877e-17 * bound > 1, layers > 8)
            self.assertLessEqual(courant(Grid(bound)), .96)
        with self.assertRaises(ValueError):
            courant(Grid(1/DT))
        self.assertEqual([math.ceil(t*1e-15/DT) for t in END_FS.values()], [16667, 53334])

    def test_fixed_horizon_preserves_failed_stopping_test(self):
        class Monitor:
            good = True
            manifest = {"end": 8}

            def evaluate(self, checkpoint):
                return {"qualified": self.good}

        monitor = Monitor()
        gate = FixedHorizon(monitor, 9)
        self.assertFalse(gate.evaluate(monitor)["qualified"])
        monitor.manifest["end"] = 9
        self.assertTrue(gate.evaluate(monitor)["qualified"])
        monitor.good = False
        self.assertFalse(gate.evaluate(monitor)["qualified"])
