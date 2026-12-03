import unittest

from scripts.loaded_ring_x_registration import key
from scripts.replay_registered_ring import certificate
from scripts.review_finer_ring_r28 import refinement


class FinerRingTest(unittest.TestCase):
    def test_unequal_mesh_ratios_recover_known_second_order_limit(self):
        predicted=[1549.+48./m**2 for m in (20,24,28)]
        result=refinement(predicted)
        self.assertTrue(result["registered_asymptotic_pass"])
        self.assertAlmostEqual(result["apparent_order"],2.,places=7)
        self.assertAlmostEqual(result["extrapolated_wavelength_nm"],1549.,places=8)
        self.assertAlmostEqual(result["remaining_fine_bias_nm"],48./28**2,places=8)

    def test_opposite_directions_or_flat_steps_remain_unqualified(self):
        for points in ([1549.,1551.,1550.],[1550.,1550.,1549.],[1549.,1550.,1550.]):
            self.assertFalse(refinement(points)["registered_asymptotic_pass"])
            self.assertIsNone(refinement(points)["apparent_order"])

    def test_only_registered_r28_target_and_complete_material_are_available(self):
        self.assertEqual(key(28,"plus-half"),"r28-plus-half-t1")
        for role,scale in (("minus-half",1),("plus-half",2),("bottom-reference",2)):
            with self.assertRaises(ValueError):key(28,role,scale)
        with self.assertRaises(ValueError):certificate(28,"registered")
        src=certificate(28,"matched")
        fine=src["cases"]["plus-half"]["0.5"]
        self.assertEqual(fine["time_steps"],156753)
        self.assertEqual(fine["operator"]["source_and_port_max_change"],0)
        self.assertLess(abs(fine["area_um2"]/fine["analytic_area_um2"]-1),1e-6)


if __name__=="__main__":
    unittest.main()
