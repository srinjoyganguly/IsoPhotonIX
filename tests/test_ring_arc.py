import unittest
import numpy as np

from scripts import review_ring_arc as arc


class RingArc(unittest.TestCase):
    def test_unavailable_flux_never_accepted(self):
        v = np.ones((4, 3, 2, 54, 4))
        v[..., :2] = [.05, .15]
        keep = np.ones(54, bool)
        keep[0] = False
        v[0, 0, 1, 12, 0] = .051
        v[1, 0, 1, 12, 3] = 0
        v[2, 0, 1, 12, 1] = np.nan
        v[3, 1, 1, 41, 1] = .151
        spectra, pulse = arc.decisions(v, keep)
        self.assertEqual(spectra["n"], 35)
        self.assertEqual(spectra["missing"][1][0][1], 1)
        self.assertEqual(spectra["missing"][2][0][1], 1)
        self.assertEqual(spectra["all_three"][0], [35, 34])
        self.assertEqual(pulse["all_three"][1], [18, 17])
        with self.assertRaises(ValueError):
            arc.decisions(v[:3], keep)

    def test_power_orientation_and_balanced_errors(self):
        s = np.ones((5,4,2,3), complex)
        s[:,1:3] = 0
        o = 1j*s/2
        measured = arc.seam.measures(o, s, 2)
        np.testing.assert_allclose(measured, np.tile([.75, abs(1-.5j), .1875, .75], (5,1)))
        s[:,3] *= -1
        np.testing.assert_allclose(arc.seam.measures(.5*s, s, 2)[:,0], -.75)

    def test_window_transform_matches_direct_on_displaced_trace(self):
        t = np.arange(0,120,.2)
        phase, weights = arc.kernels(t, {"centre_um_c":65.})
        self.assertEqual(weights.shape, (18,len(t)))
        x = np.zeros((len(t),4,2,2))
        x[340,0,0,1] = 1
        factors = np.arange(36)+1j
        fields = arc.transform(x, phase, factors)
        np.testing.assert_allclose(fields[:,0,0,1], phase[:,340]/factors)
        self.assertGreater(np.linalg.norm(fields), 0)
