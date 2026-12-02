import unittest

import numpy as np
from scripts.reconstruct_ring_components import (compare_meshes, drop_estimate, phase_crossings,
    phase_deficit_at_reference, power_at_phase_crossing, reflection_sensitivity, tangent_transfer)


class RingCompositionTests(unittest.TestCase):
    def test_phase_locks_to_arc_after_transport(self):
        w = np.linspace(1.53, 1.57, 81)
        beta = 2*np.pi*2.3/w
        bare = .95*np.exp(1j*(1.55-w)*100)
        half = tangent_transfer(bare*np.exp(1j*1.5*beta), beta, .75, .75)
        np.testing.assert_allclose(half, bare)
        roots = phase_crossings(w, half**2, np.ones(w.shape, bool))
        self.assertEqual(len(roots), 1)
        self.assertAlmostEqual(roots[0]['wavelength_um'], 1.55)
        self.assertAlmostEqual(roots[0]['dphase_rad_per_um'], -200.)

    def test_excludes_phase_branch_cuts_and_invalid_intervals(self):
        w = [1.50, 1.51, 1.52, 1.53, 1.54]
        v = np.exp(1j*np.array([3., -3., -.1, .1, .2]))
        self.assertEqual(len(phase_crossings(w, v, [1]*5)), 1)
        self.assertFalse(phase_crossings(w, v, [1,1,0,1,1]))

    def test_lossless_symmetric_coupler_known_limit(self):
        t = np.sqrt(.90)
        k = 1j*np.sqrt(.10)
        np.testing.assert_allclose(drop_estimate(np.array([t,1j*t]), [k,k], [k,k]), [1., .01/1.9**2])

    def test_weak_reflections_have_no_phase_qualification(self):
        result = compare_meshes([.01, .02j], [.01j, -.02], [True, False])
        self.assertEqual(result['common_power_samples'], 1)
        self.assertEqual(result['common_phase_samples'], 0)
        self.assertIsNone(result['all_resolved_phase_within_limit'])

    def test_reflection_bound_and_near_pole_sensitivity(self):
        t = np.array([.995 + 0j, .995j])
        r = np.array([.025j, .025j])
        bound, distance, allowed, ratio = reflection_sensitivity(t, r, [True, False])
        self.assertTrue(np.all(np.abs((t+r)**2-t**2) <= bound+1e-15))
        self.assertTrue(np.all(np.abs((t-r)**2-t**2) <= bound+1e-15))
        self.assertGreater(ratio[0], 1)
        self.assertFalse(allowed[1])


    def test_peak_height_is_estimated_only_on_qualified_neighbors(self):
        x=np.array([1.549,1.551])
        half=np.array([.9*np.exp(.04j),.9*np.exp(-.04j)])
        k=np.sqrt(1-.9**2)*np.ones(2)
        peak={'predicted_nm':1550.}
        self.assertAlmostEqual(power_at_phase_crossing(x,half,k,k,[True,True],peak),1.)
        self.assertIsNone(power_at_phase_crossing(x,half,k,k,[True,False],peak))


    def test_phase_deficit_recovers_known_index_without_applying_a_shift(self):
        wave=np.array([1.549,1.551])
        radius=3.1
        half=np.exp(-.5j*np.array([.39,.41]))
        deficit=phase_deficit_at_reference(wave,half,[True,True],1.55,radius)
        self.assertAlmostEqual(deficit['needed_round_trip_rad'],.4)
        self.assertAlmostEqual(4*np.pi**2*radius/1.55*deficit['equivalent_uniform_effective_index_change'],.4)
        self.assertIsNone(phase_deficit_at_reference(wave,half,[False,True],1.55,radius))
