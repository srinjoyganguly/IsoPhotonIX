"""Known-wave checks for the independent compact-grating incident and reflected channels."""
import unittest

import numpy as np

from scripts.measure_metric_compact_meep import flux_below, return_mode


class TestMeepRay(unittest.TestCase):
    def test_reciprocal_return_and_phase(self):
        wave=np.zeros((2,6,4,5),complex)
        weights=np.arange(1,21,dtype=float).reshape(4,5)/20
        profile=np.sqrt(weights)[None,:,:];wave[:,1]=profile
        wave[:,3]=np.cos(.25)*profile;wave[:,5]=-np.sin(.25)*profile
        expected=.5*np.cos(.25)*np.sum(weights**2)
        np.testing.assert_allclose(flux_below(wave,weights),expected)
        coef=np.array([.13+.19j,-.05-.18j])
        # Upward reciprocal rays have E*, -H*. Meep amplitudes obey exp(-i omega t).
        reverse=wave.conj()*coef[:,None,None,None];reverse[:,3:]*=-1
        np.testing.assert_allclose(return_mode(wave+reverse,wave,weights),coef)
        direct=np.array([.03+.02j,.12j])[:,None,None,None]*wave
        np.testing.assert_allclose(return_mode(wave+direct,wave,weights),0.,atol=2e-16)
        pulse=np.exp(.47j)
        np.testing.assert_allclose(return_mode((wave+reverse)*pulse,wave*pulse,weights)/pulse**2,coef)

    def test_known_geometry_regions(self):
        try:
            import meep as mp
        except ImportError:
            self.skipTest('Independent native Meep environment is required.')
        from scripts.measure_metric_compact_meep import pieces,point
        objects=pieces(mp)
        def epsilon(x,y,z):
            for obj in reversed(objects):
                if mp.is_point_in_object(point(mp,x,y,z),obj):return obj.material.epsilon_diag.x
            return 1.
        for x,y,z,n in ((-3.46,.19,.13,3.47),(-3.46,.31,.13,1.44),(-1.5,.8,.13,3.47),
                         (-1.5,1.,.13,1.44),(.2,1.4,.23,3.47),(.55,1.4,.23,1.44),(.55,1.4,.03,3.47),
                         (.55,1.6,.03,1.44),(2.,0,-2.1,3.47),(2.,0,.9,1.)):
            self.assertAlmostEqual(epsilon(x,y,z),n*n)
