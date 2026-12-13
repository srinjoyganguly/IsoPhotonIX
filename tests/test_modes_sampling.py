"""Independent gates for the strip observation and silicon interpolation campaigns."""
import gzip
import json
import unittest

import numpy as np

from scripts import check_silicon_reserved as silicon
from scripts import reduce_strip_sampling_window as strip


def receipt(name):
    return json.loads(gzip.decompress((strip.PROOF / (name + ".json.gz")).read_bytes()))


class Sampling(unittest.TestCase):
    def test_fractional_edges_and_no_extrapolation(self):
        grid = dict(y=np.array([-1., -.2, 1.]), z=np.array([-.89, .11, 1.11]),
                    ye=np.array([-1., -.6, .4, 1.]), ze=np.array([-.89, -.39, .61, 1.11]))
        np.testing.assert_allclose(strip.aperture(grid, 1.6), np.outer([.2, 1, .4], [.3, 1, .3]))
        with self.assertRaises(ValueError):
            strip.aperture(grid, 2.01)

    def test_fem_matrix_and_printed_gates(self):
        r = receipt("strip-sampling-window")
        self.assertEqual(r["protocol_sha256"], strip.digest(strip.PROTOCOL))
        control = json.loads((strip.PROOF / "strip-interface-observation.json").read_bytes())
        self.assertEqual(r["gates"], strip.gates(r["rows"], control))
        self.assertEqual([s["stage"] for s in r["rows"]],
                         [f"height{n}-span{width}" for n, width in strip.CASES])
        for row in r["rows"]:
            self.assertLess(row["volume"][1]["quasi_te_fraction"], .2)
            self.assertGreater(row["volume"][0]["quasi_te_fraction"], .8)
            self.assertTrue(np.isfinite(row["area_um2"]).all())
        self.assertFalse(r["gates"]["volume_printed_pass"][0][1])
        self.assertTrue(r["gates"]["full_printed_pass"][0][0][1][1])


class Silicon(unittest.TestCase):
    def test_exact_midpoint_and_monotonicity(self):
        row = silicon.linear_grade([[4., .008]], [10], [5, 15], [[4., .007], [4., .008]])
        self.assertEqual(row["joint_count"], 1)
        self.assertAlmostEqual(silicon.monotone_bound([.005, .009])["minimum_max_relative"], 2 / 7)
        self.assertEqual(silicon.monotone_bound([.008, .006])["minimum_max_abs"], 0.)
        with self.assertRaises(ValueError):
            silicon.linear_grade([[4., .008]], [10], [15, 25], [[4., .007], [4., .008]])

    def test_no_silent_broadcast_of_missing_data(self):
        with self.assertRaises(ValueError):
            silicon.grade([[4., .008], [4., .007]], [[4., .008]])

    def test_calibration_block(self):
        c = receipt("silicon-calibration-block")
        self.assertEqual(c["reserved_sha256"], silicon.digest(strip.PROOF / "silicon-reserved.json.gz"))
        before, after = [c["arms"][k] for k in ("retained", "excluded")]
        retained = set(before["fit"]["trained_nm"]) - set(range(765, 806, 5))
        self.assertEqual(retained, set(after["fit"]["trained_nm"]))
        self.assertFalse(retained & {810, 830})
        self.assertEqual(after["diagnostic"]["passes"], [[True, False, True], [True, True, True]])
        self.assertGreater(c["intervals"]["730"]["gap"], 0.)

    def test_fresh_and_retrospective_splits(self):
        r = receipt("silicon-reserved")
        self.assertEqual(r["protocol_sha256"], silicon.digest(silicon.PROTOCOL))
        self.assertEqual(r["amendment_sha256"], silicon.digest(silicon.AMENDMENT))
        self.assertEqual(r["supplemental"]["nm"], [640])
        self.assertEqual(r["original_import"]["eligible"], [False] + [True] * 6)
        self.assertEqual(r["transfer_protocol_sha256"], silicon.digest(silicon.TRANSFER))
        for variant in r["extended"].values():
            train = set(variant["trained_nm"])
            withheld = set(r["reserved"]["nm"] + r["legacy"]["nm"])
            self.assertFalse(train & withheld)
            self.assertEqual(train | withheld, set(range(635, 841, 5)))
        for record in r["diagnostic"]["predictions"].values():
            self.assertFalse({810, 830} & set(record["fit"]["trained_nm"]))
        self.assertEqual(r["diagnostic"]["common_k"]["feasible"], [False, False])
        self.assertFalse(r["original"]["refined"]["qualified"])
        self.assertEqual(r["transfer"]["nm"], [640, 670, 700, 730])
        for block in (r["reserved"], r["legacy"], r["transfer"]):
            for method in silicon.METHODS:
                estimates = block[method]["predicted_nk"]
                self.assertEqual(block[method], silicon.grade(block["observed_nk"], estimates))
