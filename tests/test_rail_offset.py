"""The rail extension must preserve the original physical and extraction gates."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.dispatch_rail_offset import partition
from scripts.measure_rail_offset import Case, checked, digest, registered, setup
from scripts.review_rail_offset import compare, increment_frequency, invert, observe, parity


class RailOffsetTests(unittest.TestCase):
    def setUp(self):
        self.spec, self.parent, self.cases = registered()
        self.g = self.parent["gates"]

    def test_resource_change_only_partitions_original_lanes(self):
        lanes = [partition(self.cases, i) for i in range(4)]
        self.assertEqual(list(map(len, lanes)), [27, 27, 12, 12])
        for i in range(2):
            self.assertEqual(lanes[i]+lanes[i+2], self.cases[i::2])
            self.assertTrue(all(c.mesh == 40 and not c.uniform for c in lanes[i+2]))

    def test_matrix_and_translation(self):
        self.assertEqual(len({c.name for c in self.cases}), 78)
        self.assertEqual(sum(c.uniform for c in self.cases), 6)
        self.assertEqual({c.mesh for c in self.cases}, {32, 36, 40})
        self.assertEqual({c.offset for c in self.cases}, {0., .25, .5, .75})
        for c in self.cases:
            cfg = setup(c, self.spec)
            self.assertFalse(cfg["mirror"])
            if c.uniform:
                self.assertEqual(cfg["frequency_per_um"], c.k/3.48)
                continue
            self.assertEqual(c.periods, 1)
            self.assertEqual(cfg["center_um"], [0., 1.25, c.offset/c.mesh])
            self.assertEqual(cfg["cell_um"][1:], [7, 4] if c.domain == "original" else [8, 5])
            self.assertEqual(cfg["probe_dy_um"], [0, .125, -.125, .75, -.75])
            self.assertEqual(cfg["frequency_per_um"], 1/1.55)

    def test_replay_rejects_changed_fields_or_origin(self):
        c = self.cases[-1]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            data, path = root/"traces.npz", root/"stage.json"
            data.write_bytes(b"test")
            stage = dict(**setup(c, self.spec), raw_sha256=digest(data), solver="Meep 1.35.0",
                         target="CPU", affinity=[0], dt_um_c=.5/c.mesh, steps=392*c.mesh)
            path.write_text(json.dumps(stage))
            checked(root, c, self.spec)
            data.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                checked(root, c, self.spec)
            stage.update(raw_sha256=digest(data), center_um=[0., 1.25, 0.])
            path.write_text(json.dumps(stage))
            with self.assertRaises(ValueError):
                checked(root, c, self.spec)

    def test_signed_observation(self):
        c = self.cases[6]
        t = np.arange(110, 196.25, .25)
        v = np.exp(-2j*np.pi*t/1.55)
        self.assertAlmostEqual(increment_frequency(v, .25), 1/1.55, places=13)
        raw = dict(time_um_c=t, signed_Ey=v[:, None]*[1., .9, .9, .05, .05])
        raw.update({key: np.full((50, 34), 1j if key == "Ey" else .1j)
                    for key in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")})
        self.assertTrue(all(observe(c, raw, self.g)["gates"].values()))
        raw["signed_Ey"][:, 2] *= -1
        raw["signed_Ey"][:, 3] *= 6
        raw["Ex"] *= 12
        g = observe(c, raw, self.g)["gates"]
        self.assertFalse(g["symmetry"] or g["confinement"] or g["polarization"])
        raw["Ex"] = np.empty((0, 0), complex)
        with self.assertRaises(ValueError):
            observe(c, raw, self.g)

    def test_brackets_and_curvature(self):
        ks = [1.64, 1.675, 1.71]
        self.assertTrue(invert([.64, .645, .65], ks, 1.55, .00065)["interpolation"])
        self.assertFalse(invert([.64, .641, .65], ks, 1.55, .00065)["interpolation"])
        for f in ([.64, .64, .65], [.64, .65, .63], [.65, .66, .67]):
            self.assertIsNone(invert(f, ks, 1.55, .00065)["index"])

    def test_parity_forecasts_only_from_original_32(self):
        rows = {(m, d, q): dict(index=2.5+((q+m/8) % 1)*(32/m)**2, eligible=True)
                for m in (32, 36, 40) for d in self.spec["transverse_um"]
                for q in self.spec["offsets_cells"]}
        rows[32, "enlarged", .5]["index"] = 9.
        test = parity(rows, 2.5, self.spec, 1., .12)
        self.assertTrue(test["r36_improvement"])
        self.assertTrue(test["all_parity_pass"])
        self.assertFalse(any(test["passed"]["36/original"]["same_offset"]))
        rows[32, "original", .5]["eligible"] = False
        test = parity(rows, 2.5, self.spec, 1., .12)
        self.assertIsNone(test["passed"]["36/original"]["parity"][0])
        self.assertFalse(test["all_parity_pass"])

    def test_missing_or_failed_controls_never_pass(self):
        def row(c):
            return dict(fits_per_um=[[0., .645+.25*(c.k-1.675)]], gates={"probe": True})
        rows = {c: row(c) for c in self.cases}
        result = compare(rows, self.spec, self.parent)
        self.assertTrue(result["stability_pass"])
        self.assertEqual(len(result["comparisons"]), 40)
        for c in self.cases:
            if c.offset == .5:
                rows[c]["fits_per_um"][0][1] += .001
        result = compare(rows, self.spec, self.parent)
        self.assertFalse(result["stability_pass"])
        self.assertTrue(all(result["registration_sensitive"].values()))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False))["registration_sensitive"],
                         {"original": True, "enlarged": True})
        uniform = Case(40, "uniform", 0, 2, 1.675)
        rows[uniform]["gates"]["probe"] = False
        result = compare(rows, self.spec, self.parent)
        self.assertIsNone(result["comparisons"]["range/40/original"]["passed"])
        self.assertIsNone(result["registration_sensitive"]["original"])
        del rows[uniform]
        with self.assertRaises(KeyError):
            compare(rows, self.spec, self.parent)
