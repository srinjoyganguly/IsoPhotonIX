"""Geometry, finite-area normalization and hardware admission checks for the metric grating."""
import unittest

import numpy as np

from scripts.calibrate_finite_grating import grid, settings, straight_silicon_coverage
from scripts.finite_grating_metric_grid import area_fractions, mesh, permittivity_planes, validate_grid
from scripts.qualify_finite_metric import widths
from scripts.metric_observation_plane import center_observation


class PhysicalGrid(unittest.TestCase):
    def test_uniform_geometry_limit_and_known_volumes(self):
        m=settings('tidy3d',12)
        _,_,(x,y,_)=grid(m)
        dx=1/12
        current=straight_silicon_coverage(m,x,y)
        metric=area_fractions(m,x-dx/2,x+dx/2,y-dx/2,y+dx/2)
        for old,new in zip(current,metric,strict=True):
            np.testing.assert_allclose(old,new,atol=1e-11,rtol=0)
        for fine in (10,20,40):
            report=validate_grid(fine)
            self.assertLess(max(report['max_neighbour_ratio']),1.4)
            np.testing.assert_allclose(report['layers_um'],[.10,.16],atol=1e-13,rtol=0)

    def test_native_field_plane_is_exact_and_preserves_hardware_shape(self):
        for nm in (10,20,40):
            _,_,outer=mesh(nm)
            physical,face=center_observation(outer)
            self.assertEqual(len(physical),len(outer))
            self.assertAlmostEqual((physical[face]+physical[face+1])/2,.93,places=14)
            np.testing.assert_array_equal(outer[outer<=.68],physical[physical<=.68])
            np.testing.assert_array_equal(outer[outer>=1.18],physical[physical>=1.18])
            self.assertLess(max(abs(np.diff(physical).min()/np.diff(outer).min()-1),0),.11)

    def test_isolated_tooth_and_residual_actual_values(self):
        x,y,z=mesh(20)
        # Select physical windows at the centres of a tooth and a groove, the middle of the silicon film, and top oxide.
        xi=lambda loc:int(np.argmin(abs((x[:-1]+x[1:])/2-loc)))
        yi=int(np.argmin(abs((y[:-1]+y[1:])/2)))
        zi=lambda loc:int(np.argmin(abs(z[:-1]-loc)))
        needed={zi(.05),zi(.18),zi(.45)}
        layers={k:v[:,yi] for k,v in enumerate(permittivity_planes((x,y,z),1)) if k in needed}
        self.assertAlmostEqual(1/layers[zi(.05)][xi(.55)],3.47**2,places=5)
        self.assertAlmostEqual(1/layers[zi(.18)][xi(.23)],3.47**2,places=5)
        self.assertAlmostEqual(1/layers[zi(.18)][xi(.55)],1.44**2,places=5)
        self.assertAlmostEqual(1/layers[zi(.45)][xi(.23)],1.44**2,places=5)

    def test_aperture_clips_in_physical_units(self):
        e=np.array([-2.,-1.3,-1.,-.6,-.2,.15,.5,1.,1.6,2.])
        for colocation in (True,False):
            self.assertEqual(np.sum(widths(e,colocation)),4.)
            self.assertAlmostEqual(np.sum(widths(e,colocation,.1)),3.8,places=14)
            with self.assertRaises(ValueError):
                widths(e,colocation,2.1)
