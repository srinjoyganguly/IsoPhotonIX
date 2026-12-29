"""Staggered field readout controls, including the failed first prediction."""
import gzip
import json
import unittest

import numpy as np

from scripts.check_strip_yee_edges import PLAN, PARENT, bounded
from scripts.review_strip_yee import PROOF, digest, reconstruct, trace_errors


class YeeReadout(unittest.TestCase):
    def setUp(self):
        grid = self.grid = dict(y=np.array([-1., 0., .5]), z=np.array([0., .3, .8, 1.]))
        raw = self.raw = {}
        for name in ("Ex", "Ey", "Ez"):
            for axis, v in grid.items():
                if name == "E"+axis:
                    v = np.r_[v[0]-.1, (v[1:]+v[:-1])/2, v[-1]+.1]
                raw[name+"_"+axis] = v
            y, z = np.meshgrid(raw[name+"_y"], raw[name+"_z"], indexing="ij")
            a = 1+y+2j*z
            a[(y < -1) | (y > .5) | (z < 0) | (z > 1)] = 0
            raw[name] = np.stack([a, -2j*a])

    def test_uniform_edge_completion_and_interior(self):
        original, _ = reconstruct(self.raw, self.grid)
        field, moments = bounded(self.raw, self.grid)
        y, z = np.meshgrid(self.grid["y"], self.grid["z"], indexing="ij")
        np.testing.assert_allclose(field[0, 0], 1+y+2j*z)
        np.testing.assert_allclose(field[0, 1], 1+np.clip(y, -.5, .25)+2j*z)
        np.testing.assert_allclose(field[0, 2], 1+y+2j*np.clip(z, .15, .9))
        np.testing.assert_allclose(field[1], -2j*field[0])
        np.testing.assert_array_equal(field[..., 1:-1, 1:-1], original[..., 1:-1, 1:-1])
        self.assertGreater(moments[0, 1, 1, 1], abs(field[0, 1, 1, 1])**2)
        self.assertTrue(np.all(self.raw["Ey"][:, 0] == 0))

    def test_reject_nonzero_exterior_and_extrapolation(self):
        with self.assertRaises(ValueError):
            reconstruct(self.raw, dict(self.grid, y=np.array([-1.1, 0, .5])))
        self.raw["Ez"][0, 0, -1] = 1
        with self.assertRaises(ValueError):
            bounded(self.raw, self.grid)

    def test_normal_component_order(self):
        q = np.ones((4, 3, 3), dtype=complex)
        q[0, 0, 0] += 4j
        q[1, 1, 1] += 8
        target = abs(q.mean(axis=0)[[2, 0, 1]])**2
        masks = dict(vertical=np.arange(3) == 0, horizontal=np.arange(3) == 1)
        for errors in trace_errors(q, target, masks).values():
            self.assertEqual(errors[0][0], 0.)
            self.assertGreater(errors[1][0], 0.)

    def test_recorded_boundary_failure_and_holdout(self):
        self.assertEqual(digest(PARENT), json.loads(PLAN.read_bytes())["parent"])
        result = json.loads(gzip.decompress(PARENT.read_bytes()))
        for row in result["local"]:
            r = row["scores"]["quasi_TM"]
            self.assertFalse(r["passes"])
            self.assertTrue(r["sidewall_discriminated"])
            self.assertGreater(r["residual"]["full"]["E"], 1e-5)
        new = json.loads(gzip.decompress((PROOF/"strip-yee-boundary.json.gz").read_bytes()))
        self.assertEqual(digest(PLAN), new["protocol"])
        self.assertEqual(new["stages"][-1]["meta"]["grid"], 90)
        self.assertTrue(new["heldout_boundary_supported"])
        self.assertFalse(new["stages"][-1]["corrected"]["quasi_TM"]["within_printed"][0])
