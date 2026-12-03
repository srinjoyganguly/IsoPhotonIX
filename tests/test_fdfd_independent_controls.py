"""Test the independent signed phase, continuum flux, mode masks and face-plane Fresnel controls."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_periodic_fdfd import compare,within
from analyze_fdfd_refinement import transformed
from qualify_periodic_fdfd import cases,analytic,exterior


class IndependentPeriodicControls(unittest.TestCase):
    def test_fresnel_series_agrees_with_four_unknown_boundary_matching(self):
        for name,angle,_,cfg in cases():
            if name!='uniform':continue
            orders=np.arange(-2,3);expected=analytic(cfg,orders);center=2
            for i,wl in enumerate(cfg['wavelength_um']):
                tangential=cfg['top_index']*np.sin(np.deg2rad(angle))
                n=cfg['layers'][0]['ridge_index'];qa,qm,qb=np.sqrt(np.array([cfg['top_index'],n,cfg['bottom_index']])**2-tangential**2)
                delta=2*np.pi/wl*qm*cfg['layers'][0]['thickness_um'];forward=np.exp(1j*delta);backward=forward.conjugate()
                # Unknowns r, a, b, t. Enforce tangential E and H at each physical face.
                matrix=np.array([[1,-1,-1,0],[-qa,-qm,qm,0],[0,forward,backward,-1],[0,qm*forward,-qm*backward,-qb]],complex)
                values=np.linalg.solve(matrix,np.array([-1,-qa,0,0]))
                np.testing.assert_allclose([expected['r'][i,center],expected['t'][i,center]],values[[0,3]],atol=1e-13)

    def test_missing_signed_order_and_low_power_masks(self):
        cfg=next(c for name,theta,shift,c in cases() if name=='historical_multiorder')
        a=analytic(cfg,np.arange(-3,4));b={k:v.copy() for k,v in a.items()}
        clean=compare(cfg,a,b)
        self.assertGreater(clean['withheld_phases'],0)
        self.assertEqual(clean['max_phase_rad'],0)
        b['valid_bin'][0]=False
        partial=compare(cfg,a,b)
        self.assertFalse(within(partial,.02,.08))
        self.assertEqual(partial['unqualified_wavelengths_um'],[1.5])
        b['orders'][2]=11
        with self.assertRaisesRegex(ValueError,'Missing native propagating order'):compare(cfg,a,b)
        b={k:v.copy() for k,v in a.items()};b['wavelength_um'][0]+=.001
        with self.assertRaisesRegex(ValueError,'wavelengths differ'):compare(cfg,a,b)

    def test_translation_rotates_opposite_orders_in_opposite_directions(self):
        cfg=next(c for name,theta,shift,c in cases() if name=='historical_multiorder');orders=np.arange(-1,2)
        a=analytic(cfg,orders)
        for k in ('r','t'):
            a[k][:]=.3+.1j;a['power_'+k][:]=.1
        shifted=transformed(a,1/8)
        for k in ('r','t'):
            np.testing.assert_allclose(shifted[k][:,0]/a[k][:,0],np.exp(1j*np.pi/4))
            np.testing.assert_allclose(shifted[k][:,2]/a[k][:,2],np.exp(-1j*np.pi/4))
        q=compare(cfg,shifted,a)
        self.assertAlmostEqual(q['max_phase_rad'],np.pi/4)
        self.assertEqual(q['max_power'],0)
        self.assertFalse(within(q,.02,.08))

    def test_oblique_signed_orders_use_the_matching_exterior_index(self):
        cfg=next(c for name,theta,shift,c in cases() if name=='uniform' and theta==25)
        (top,bottom),q0=exterior(cfg,1.67,np.array([-1,0,1]))
        self.assertGreater(abs(q0),0)
        self.assertGreater(bottom[0].real,top[0].real)
        self.assertAlmostEqual(top[1].real,q0)
        self.assertEqual(top[2].real,0.);self.assertGreater(top[2].imag,0)
