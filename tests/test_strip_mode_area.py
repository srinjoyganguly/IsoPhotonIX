"""Check physical quadrature, saved strip gates, and the installed SDK's public evidence."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from backend.benchmarks import component_benchmark_report
from backend.mode_area import dual_widths, electric_mode_area
from backend.strip_area_evidence import read_strip_area


VERIFICATION = Path(__file__).resolve().parents[1] / "docs/verification"


class TestStripArea(unittest.TestCase):
    def test_uniform_clipped_aperture_and_nonuniform_complex_modes(self):
        y = dual_widths([-0.35, -0.1, 0.05, 0.27], [-0.14, 0.16])
        z = dual_widths([-0.6, -0.28, 0.12, 0.4], [-0.45, 0.45])
        area = np.outer(y, z)
        self.assertAlmostEqual(area.sum(), .3 * .9)
        field = np.ones((2, 3, 4, 4), dtype=complex)
        field[0, 0] *= 3j
        field[1, :, 1:, 1:] *= 2 + 3j
        weight = np.sum(np.abs(field)**2, axis=1)
        expected = np.sum(weight * area, axis=(1, 2))**2 / np.sum(weight**2 * area, axis=(1, 2))
        self.assertAlmostEqual(expected[0], .27)
        for scale in (1, 2j, 1e-150, 1e150):
            actual = electric_mode_area(field[:, [2, 0, 1]] * scale, area)
            np.testing.assert_allclose(actual, expected, rtol=2e-14)

    def test_large_field_outside_the_physical_aperture(self):
        field = np.full((3, 2, 2), 1e-150 + 1e-150j)
        field[:, 0, 0] = 1e150
        weights = np.array([[0., .2], [.1, .4]])
        self.assertAlmostEqual(electric_mode_area(field, weights), .7)

    def test_invalid_and_unsampled_field(self):
        for nodes, interval in (([0,0], [0,.1]), ([0,1], [-1,1]), ([0,np.nan], [0,1])):
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                dual_widths(nodes, interval)
        field = np.zeros((3,2,2))
        for weights in (np.ones((2,2)), np.ones((1,1)), np.full((2,2),np.nan), -np.ones((2,2))):
            with self.assertRaises(ValueError):
                electric_mode_area(field, weights)
        field[:, 0, 0] = 1
        with self.assertRaises(ValueError):
            electric_mode_area(field, np.array([[0.,0.],[0.,1.]]))

    def test_public_record_and_checks(self):
        result = read_strip_area(VERIFICATION)
        self.assertEqual(result["observation_grid"]["passes"], [True, False])
        observable = result["interface_observation"]
        self.assertTrue(observable["gates"]["quasi_TM"]["printed_equal_field_pass"])
        self.assertEqual(observable["modes"]["quasi_TM"]["observations"][0]["boundary_nodes"], 68)
        self.assertEqual(result["order"], ["quasi-TE", "quasi-TM"])
        self.assertEqual(result["published_area_um2"], [.19145485, .35608204])
        self.assertEqual([row["grid_resolution"] for row in result["rows"]], [15,30,60,90,120,150])
        self.assertEqual(result["primary_gates"]["adjacent_60_to_90_area"], [False, False])
        self.assertEqual(result["fine_gates"]["two_consecutive_area_changes"], [True, False])
        self.assertEqual(result["fine_gates"]["finest_area_vs_published"], [True, False])
        self.assertEqual(result["fine_gates"]["finest_area_vs_mpb"], [True, True])
        self.assertAlmostEqual(result["rows"][-1]["area_um2"][1], .34053452274394)
        self.assertEqual(component_benchmark_report()["strip_area"], result)
        explicit = component_benchmark_report(VERIFICATION / "public-component-comparisons.json")
        self.assertNotIn("strip_area", explicit)

    def test_unbound_record_cannot_be_served(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for file in (*VERIFICATION.glob("strip-mode-area*.json"), *VERIFICATION.glob("strip-area-independent-fem*.json"),
                         *VERIFICATION.glob("strip-observation-grid*.json"), *VERIFICATION.glob("strip-interface-observation*.json"),
                         VERIFICATION / "strip-operator-sampling.json"):
                shutil.copyfile(file, folder / file.name)
            path = folder / "strip-mode-area.json"
            document = json.loads(path.read_bytes())
            document["native_field_records"][0]["reconstructed_area_um2"][0] *= 1.001
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "registered protocol or original result"):
                read_strip_area(folder)
