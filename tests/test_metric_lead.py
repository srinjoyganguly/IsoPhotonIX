import argparse
import unittest

import numpy as np

from scripts import metric_lead as lead, metric_physical_study as dispatcher
from scripts.finite_grating_metric_grid import mesh, permittivity_planes, settings


class LeadControl(unittest.TestCase):
    def test_dispatch_and_both_unchanged_interiors(self):
        parser = argparse.ArgumentParser()
        dispatcher.cli(parser)
        model = settings("tidy3d", 12)
        x, y, z = mesh(20)
        for study, (_, parent) in lead.GRID.items():
            args = parser.parse_args(dispatcher.arguments(study))
            self.assertIs(dispatcher.module(args.physical_study), lead)
            self.assertIs(dispatcher.mesh_x(x, model, 40, study), x)
            a = parent.taper_grid(x)
            b = dispatcher.mesh_x(x, model, 20, study)
            self.assertEqual(lead.check_extension(a, b, 9), 78)
            # Check both residual slab and ridge on all three staggered components.
            for field in range(3):
                slab = y[len(y)//2:]
                zband = np.array([0., .08, .1, .12, .22, .26])
                p, q = [permittivity_planes((g, slab, zband), field) for g in (a,b)]
                for old, new in zip(p, q, strict=True):
                    np.testing.assert_array_equal(new[87:], old[9:])
                    np.testing.assert_array_equal(new[:87], np.tile(old[7], (87,1)))

    def test_reject_changed_lead_pml_or_monitor_edges(self):
        x = np.arange(10.)
        y = np.arange(-6., 10.)
        self.assertEqual(lead.check_extension(x, y, 2), 6)
        for i in (0, 2, 3, 9, -1):
            changed = y.copy()
            changed[i] += .00001
            with self.assertRaises(AssertionError):
                lead.check_extension(x, changed, 2)
        with self.assertRaises(ValueError):
            lead.check_extension(x, y[1:], 2)
        with self.assertRaises(ValueError):
            lead.vertical(x, "other")
