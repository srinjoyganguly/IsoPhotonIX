import importlib.util
import unittest

import numpy as np

from scripts.isolated_ring_bend_material import half_ring_inverse, half_ring_planar
from scripts.ring_wall_tensor import wall_inverse


class IsolatedRingBendTests(unittest.TestCase):
    def test_area_seam_and_gap_are_physical(self):
        for r in (20, 24):
            dx = 1/r
            for shift in (0.,.5):
                coord = (np.arange(-5*r,5*r)+shift)*dx
                f,_,_ = half_ring_planar(coord,coord,dx,3.1,.4,.1,'bend')
                # Exact material area including two truncated straight leads.
                end = coord[-1]+dx/2
                expected = np.pi*3.1*.4 + 2*end*.4
                self.assertAlmostEqual(float(f.sum()*dx**2), expected, places=10)
                bus,_,_ = half_ring_planar(coord,coord,dx,3.1,.4,.1,'bus-reference')
                combined,_,_ = half_ring_planar(coord,coord,dx,3.1,.4,.1,'coupler')
                np.testing.assert_allclose(combined, f+bus, atol=1e-14)
                self.assertFalse(np.any((f>1e-10)&(bus>1e-10)))

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'The archived ring worker imports SciPy.')
    def test_matches_loaded_reciprocal_ring_operators_below_tangency(self):
        from scripts.calibrate_loaded_ring3d import disk_fractions, lateral_fraction, permittivity
        g = dict(shape=(52,52,12), resolution=20, radius_um=.65, width_um=.24,
                 height_um=.18, edge_gap_um=.10, bus_y_um=.99, top_index=1.,
                 substrate_index=1.44, silicon_index=3.48, origin_um=(-1.3,-1.3,-.30))
        loaded = wall_inverse(g, False, disk_fractions, lateral_fraction, permittivity)
        isolate = half_ring_inverse(g, 'coupler')
        low=slice(0,25)
        np.testing.assert_allclose(isolate[:,: ,low,:], loaded[:,: ,low,:], atol=2e-7)
        with self.assertRaises(ValueError):
            half_ring_inverse(g,'unknown')

    def test_fixed_gauge_deembedding_and_return_subtraction(self):
        from scripts.isolated_ring_bend import coefficient, group_index
        w=np.linspace(1.5,1.6,201)
        k=2*np.pi/w
        prior=2.4*np.ones_like(w)
        beta=k*prior
        incident=np.exp(1j*(k*2.1 + .37))
        ref,dev=np.zeros((2,len(w),2,2),complex)
        ref[:,0,1]=dev[:,0,1]=incident
        ref[:,0,0]=.003j*incident
        ref[:,1,1]=incident*np.exp(1j*beta)
        radius=3.1
        tangent=-.98*np.exp(1j*k*np.pi*radius*2.47)
        leads=np.exp(1j*1.5*beta)
        expected_r=.004*np.exp(.5j)
        dev[:,1,0]=incident*tangent*leads
        dev[:,0,0]=incident*expected_r*leads+ref[:,0,0]
        result=coefficient(ref,dev,prior,w,1.,1.5)
        np.testing.assert_allclose(result['t_tangent'],tangent,atol=1e-12)
        np.testing.assert_allclose(result['r_tangent'],expected_r,atol=1e-12)
        self.assertAlmostEqual(group_index(w,tangent,radius),2.47,places=10)

    def test_return_arrival_windows_reconstruct_complex_reflection(self):
        from scripts.isolated_ring_bend import return_arrivals
        t = .1*np.arange(1, 201)
        incident = np.cos(2*np.pi*t/1.55)*np.exp(-((t-3)/1.2)**2)
        reflected = .04*np.cos(2*np.pi*t/1.55+.5)*np.exp(-((t-13)/1.2)**2)
        ref = dict(time_um_c=t, basis_wavelengths_um=[1.55], projections=np.zeros((len(t),2,1,2)))
        ref['projections'][:,0,0,1] = incident
        ref['projections'][:,0,0,0] = .001*incident
        dev = dict(ref, projections=ref['projections'].copy())
        dev['projections'][:,0,0,0] += reflected
        result = return_arrivals(ref,dev,100)
        terms = [complex(*row['s11_physical_contribution_1550']) for row in result['windows']]
        self.assertAlmostEqual(sum(terms),complex(*result['total_s11_physical']),places=12)
        self.assertEqual(np.argmax(np.abs(terms)),2)
        phase_weight = np.exp(2j*np.pi*t/1.55)
        self.assertAlmostEqual(sum(terms),(phase_weight @ reflected)/(phase_weight @ incident),places=10)
