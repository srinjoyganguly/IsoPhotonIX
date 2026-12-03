import unittest
import numpy as np

from scripts.ring_azimuthal_receiver import ANGLES, OFFSETS, receiver_grid, synthetic, temporal_phasors
from scripts.review_ring_azimuthal import frequency


class RingAzimuthalTest(unittest.TestCase):
    def test_native_stagger_and_bilinear_weights_preserve_linear_Hz(self):
        g=dict(resolution=20,radius_um=3.1,shape=(236,218,70),ring_x_shift_cells=.5)
        rows,cols,weights=receiver_grid(g)
        nx,ny,_=g["shape"]
        x=(rows+.5-nx/2)/g["resolution"]
        y=(cols+.5-ny/2)/g["resolution"]
        actual=((2*x+3*y)*weights).sum(axis=0)
        q=2*np.pi*np.arange(ANGLES)/ANGLES
        r=(g["radius_um"]+np.asarray(OFFSETS))[:,None]
        exact=2*(.5/20+r*np.cos(q))+3*r*np.sin(q)
        np.testing.assert_allclose(actual,exact,atol=1e-6,rtol=1e-7)

    def test_nonzero_odd_grid_origin_recovers_signed_complex_ratio(self):
        self.assertTrue(synthetic()["pass_control"])

    def test_all_windows_and_radii_recover_the_circulating_mode(self):
        t=np.arange(640)/64
        q=2*np.pi*np.arange(ANGLES)/ANGLES
        expected=.3-.2j
        carrier=np.exp(24j*q)+expected*np.exp(-24j*q)
        temporal=np.real(np.exp(-2j*np.pi*t[:,None])*carrier[None,:]).astype(np.float32)
        source=temporal[:,None,:]*np.array([1,.8,1.1])[None,:,None]
        r=frequency(t,source,1.)
        self.assertTrue(r["paired_mode_qualified"])
        self.assertTrue(r["counter_phase_qualified_all_samples"])
        self.assertEqual(r["dominant_orders"],[24])
        for row in r["samples"]:
            np.testing.assert_allclose(row["ratio_real_imag"],[expected.real,expected.imag],atol=1e-7)

    def test_fractional_time_boundary_is_native_floor(self):
        t=np.arange(26,dtype=float)/8
        data=np.ones((26,2))
        expected=temporal_phasors(t[:20],data[:20],1.,1.)
        np.testing.assert_array_equal(expected,temporal_phasors(t,data,1.,.8))


if __name__=="__main__":
    unittest.main()
