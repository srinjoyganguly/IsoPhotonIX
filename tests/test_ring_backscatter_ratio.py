import unittest

import numpy as np

from scripts.check_ring_backscatter_ratio import characterize


class RingBackscatterRatioTests(unittest.TestCase):
    def setUp(self):
        self.center = 1.55
        self.fwhm_nm = 1.5
        self.waves = np.linspace(1.547,1.553,121)
        omega = 2*np.pi*.299792458*(1/self.waves-1/self.center)
        self.s = np.zeros((3,len(self.waves),4),complex)
        self.s[:,:,2] = np.exp(1j*omega*90)/(1+1j*omega/.0006)
        self.s[:,:,3] = self.s[:,:,2]*(.00013*np.exp(.28j))/(.0005-1j*omega)
        self.valid = np.ones((len(self.waves),4),bool)
        self.floor = np.zeros_like(self.valid,dtype=float)
        self.width = dict(peak_um=self.center,fwhm_nm=self.fwhm_nm)

    def measure(self):
        return characterize(self.waves,self.s,self.valid,self.floor,self.width,3)

    def test_affine_ratio_recovers_passive_exact_complex_transfer(self):
        result = self.measure()
        self.assertTrue(result["qualified"])
        self.assertTrue(result["all_windows_passive_sign"])
        for row in result["windows"]:
            self.assertEqual(row["within_joint_tolerances"],result["holdouts"])
            self.assertLess(row["maximum_absolute_phase_residual_rad"]["value"],1e-12)
            self.assertLess(row["maximum_absolute_power_residual"]["value"],1e-12)
            self.assertAlmostEqual(row["affine_zero_omega_relative_to_peak_per_fs"][1],-.0005)
            self.assertAlmostEqual(row["conditional_inverse_slope_magnitude_per_fs"],.00013)

    def test_localized_phase_error_fails_even_with_unchanged_power(self):
        core = abs(self.waves-self.center)<.00044
        self.s[:,core,3] *= np.exp(.5j)
        result = self.measure()
        self.assertTrue(result["coverage_pass"])
        self.assertFalse(result["qualified"])
        for r in result["windows"]:
            self.assertAlmostEqual(r["maximum_absolute_phase_residual_rad"]["value"],.5)
            self.assertLess(r["maximum_absolute_power_residual"]["value"],1e-12)

    def test_unresolved_anchor_is_rejected_before_division(self):
        left = self.waves<self.center
        self.floor[left,3] = 2
        result = self.measure()
        self.assertFalse(result["qualified"])
        self.assertIn("anchor",result["reason"])

    def test_sparse_spectral_support_cannot_pass_on_central_bins_alone(self):
        self.valid[abs(self.waves-self.center)>.00084,:]=False
        result=self.measure()
        self.assertFalse(result["coverage_pass"])
        self.assertFalse(result["qualified"])
        self.assertGreaterEqual(result["within_0p3_FWHM"],3)
        self.assertEqual(result["outside_0p6_FWHM"],0)


if __name__=="__main__":
    unittest.main()
