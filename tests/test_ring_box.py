import gzip
import json
import unittest

import numpy as np

from scripts import review_ring_box as study


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


class RingBox(unittest.TestCase):
    def test_grid_seam_cut_and_reversed_normal(self):
        for rec in read(study.OUTPUT.with_name("ring-arm.json.gz"))["records"]:
            g = rec["stages"][0]["geometry"]
            m = g["resolution"]
            grid = study.box.receivers(g, "loaded")
            old = study.box.arm.receivers(g, "open")["xyz_grid"]
            study.grid_check(grid, old)
            centre = np.array(g["shape"])/2 + [.5-3.1*m, 0, .5]
            xyz = grid["xyz_grid"]
            for k in range(6):
                d = (xyz[k]-centre)/m
                study.close(d[..., k//2], (-1)**(k+1)*.875)
                study.close(np.max(abs(np.delete(d, k//2, axis=-1))), .875-.5/m)
            grid["axes"][2] = [2, 0]
            with self.assertRaises(AssertionError):
                study.grid_check(grid, old)

    def test_complex_transform_and_signed_quadrature(self):
        rng = np.random.default_rng(5)
        a = rng.standard_normal((14, 7, 4, 3, 2))
        w = rng.normal(size=(2, 14))+1j*rng.normal(size=(2, 14))
        study.close(study.transform(w, a), np.einsum("ij,jkabc->ikabc", w, a))
        x = np.array([1j, 2, 1, -2j])[:, None, None]
        y = np.array([2j, 0, 0, -1j])[:, None, None]
        study.close(study.powers(x, y, 2), [-.5, -.25, .25])
        self.assertEqual(study.aperture(x, y, 2)["change"], 1)
        with self.assertRaises(ValueError):
            study.aperture(x, 0*y, 2)

    def test_all_windows_against_parent(self):
        data = read(study.OUTPUT)
        prior = read(study.OUTPUT.with_name("ring-arm.json.gz"))
        self.assertEqual(data["arm_sha256"], prior["full_sha256"])
        self.assertEqual(data["reducer_sha256"], study.sha(study.__file__))
        self.assertEqual(data["protocol_sha256"], study.sha(study.box.RULE))
        self.assertEqual(data["windows"], prior["windows"])
        self.assertEqual(data["wave_um"], prior["wave_um"])
        for r, parent in zip(data["records"], prior["records"], strict=True):
            west = parent["passages"][1]
            self.assertEqual(r["summary"], study.summary(r["rows"]))
            self.assertEqual(r["summary"]["eligible"], {24: 6, 28: 10}[r["mesh"]])
            self.assertFalse(r["summary"]["widening_sufficient"])
            self.assertIsNone(r["rows"][r["fixed_index"]]["joint_pass"])
            self.assertEqual(len(r["rows"]), 36)
            for j, row in enumerate(r["rows"]):
                w, k = divmod(j, 18)
                previous = west["bands"][w][k]
                comp = previous["comparisons"][0]
                self.assertIs(row["joint_pass"], comp["joint_pass"])
                self.assertEqual(row["eligible"], comp["joint_pass"] is not None)
                n = row["narrow"]
                self.assertEqual(n["open"], previous["controls"][0]["net"])
                self.assertEqual(n["loaded"], comp["net"])
                self.assertEqual(n["field_error"], comp["field_error"])
                self.assertEqual(abs(n["change"]), comp["flux_error"])
                for a in (n, row["wide"]):
                    self.assertEqual(a["field_pass"], a["field_error"] <= .15)
                    self.assertEqual(a["flux_pass"], abs(a["change"]) <= .05)
                np.testing.assert_allclose(np.subtract(row["face_loaded"], row["face_open"]),
                                           row["face_change"], atol=1.1e-12, rtol=1e-7)
                self.assertAlmostEqual(sum(row["face_change"]), row["outward_change"], delta=5e-13)
