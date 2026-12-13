"""Direction, flux and Yee-grid regression checks independent of the saved device."""
import unittest

import numpy as np

from scripts.measure_ring_directional_cuts import OFFSETS, make_observer, stencil, surfaces
from scripts.reduce_ring_directional_cuts import fit_fields, flux, split, weights, window


class DirectionalCuts(unittest.TestCase):
    def test_dual_projection_and_held_out_sign(self):
        forward = np.array([1., .4, -.8, 2.])[:, None, None]
        backward = forward.copy()
        backward[2:] *= -1
        scale = np.sqrt(flux(forward, 1.))
        forward /= scale
        backward /= scale
        dual = weights(forward, 1.)
        phase = np.exp(1j*24*np.deg2rad([-2, 0, 2]))[:, None, None, None]
        for ccw, cw in ((1, 0), (0, 1), (.8j, .6), (.2+.6j, -.4j)):
            field = ccw*forward*phase + cw*backward*phase.conj()
            np.testing.assert_allclose(dual @ field[1].ravel(), [ccw, cw], atol=1e-12)
            a, b = split(field, 24)
            np.testing.assert_allclose(a, ccw*forward, atol=1e-12)
            np.testing.assert_allclose(b, cw*backward, atol=1e-12)
            self.assertAlmostEqual(flux(field[1], 1.), abs(ccw)**2 - abs(cw)**2)
            self.assertTrue(fit_fields(field, 1., 24)["check"])
            field[1] *= .6
            self.assertFalse(fit_fields(field, 1., 24)["check"])

    def test_all_yee_lattices_and_two_time_levels(self):
        from types import SimpleNamespace
        shape = (12, 14, 10)
        xyz = np.array([[[[4.2, 5.7, 3.8]]], [[[7.5, 6.6, 5.4]]]])
        grid = dict(xyz_grid=xyz, theta=np.array([0., -np.pi/2]))
        ii = np.moveaxis(np.indices(shape), 0, -1)
        # Linear spatial fields give a direct independent interpolation check.
        coeff = np.array([1.2, .8, -1.5])
        fields = np.array([(ii + off) @ coeff + k for k, off in enumerate(OFFSETS)])
        sample = make_observer(grid, {"shape":shape}, np)
        old = SimpleNamespace(H=fields[3:]-3)
        new = SimpleNamespace(E=fields[:3], H=fields[3:]+3)
        values = sample(new, old)[:, :, 0, 0]
        a, b = (xyz @ coeff).ravel()
        np.testing.assert_allclose(values, [[-a, a+2, -a-3, a+5], [b+1, b+2, b+4, b+5]], atol=2e-6)
        with self.assertRaises(ValueError):
            stencil(-xyz, shape, OFFSETS[0])

    def test_angular_origin_aperture_and_clock(self):
        for mesh, shape, port in [(24, (284,262,84), (49,23,20)), (28,(332,306,96),(58,27,23))]:
            g = dict(shape=shape, resolution=mesh, ports=[port], bus_y_um=3.6,
                     radius_um=3.1, half_ap=round(.9*mesh))
            cuts = surfaces(g)
            xy = (cuts["xyz_grid"][:-1, ..., :2] - np.array(shape[:2])/2 - [.5, 0])/mesh
            distances = np.linalg.norm(xy, axis=-1)
            np.testing.assert_allclose(distances + cuts["u_um"][None,:,None], 3.1)
            self.assertEqual(cuts["theta"].size, 25)
        t = np.arange(.1, 180, .1)
        with self.assertRaises(ValueError):
            window(t, 166, 20, 1.55)

    def test_archived_windows_and_evidence_chain(self):
        import csv
        import gzip
        import io
        import json
        from scripts.export_ring_directional_fields import table
        from scripts import measure_ring_directional_cuts as obs, reduce_ring_directional_cuts as fit

        with gzip.open(fit.PROTOCOL.with_name("ring-directional-cuts.json.gz")) as stream:
            data = json.load(stream)
        self.assertEqual(data["protocol_sha256"], fit.sha(fit.PROTOCOL))
        self.assertEqual(data["previous_transit_sha256"], fit.sha(fit.TIMES))
        self.assertEqual(data["reducer_sha256"], fit.sha(fit.__file__))
        rows = list(csv.DictReader(io.StringIO(table(data["records"]))))
        self.assertEqual(len(rows), 2*8*2*2*9)
        self.assertEqual(len({tuple(list(row.values())[:6]) for row in rows}), len(rows))
        self.assertEqual([r["mesh"] for r in data["records"]], [24, 28])
        for r in data["records"]:
            for stage in r["stages"]:
                self.assertEqual(stage["identity"]["observer"], fit.sha(obs.__file__))
                self.assertEqual(stage["performance"]["platform"], "gpu")
                self.assertEqual(max(stage["prefix_relative_l2"].values()), 0)
            self.assertTrue(all(c["passed"] for c in r["straight"]))
            for p in r["passages"]:
                if p["angle_deg"] not in (0,180):
                    continue
                for band in p["waves"]:
                    gates = band["windows"]
                    sign = 1 if p["path"] == "ccw" else -1
                    self.assertGreater(sign*gates[4]["net"], 0)
                    self.assertEqual(sum(v["packet"] for v in gates), 7 if sign == 1 else 0)
        # No reverse estimate crossing the launch. No unqualified arc can become a result.
        recalculated = fit.arc_shifts(data["records"])
        self.assertEqual(len(recalculated), 24)
        for a, b in zip(recalculated, data["shifts"], strict=True):
            self.assertFalse(a["individual_window_tests_pass"])
            np.testing.assert_allclose(a["repeated_arc_shift_nm"], b["repeated_arc_shift_nm"], atol=1e-5)
            if a["path"] == "cw":
                self.assertNotIn(-90, (a["start"], a["end"]))

    def test_undefined_phase_and_wrap(self):
        from scripts.reduce_ring_directional_cuts import background_change, phasespan
        self.assertIsNone(background_change(1j, 0j))
        self.assertIsNone(background_change(0j, 1j))
        angles = np.exp(1j*np.array([-np.pi+.02, np.pi-.01]))
        self.assertAlmostEqual(phasespan(angles), .03)
