"""Signed plane transport, DFT weights, and historic geometry invariants of the loaded ring."""
import unittest
import numpy as np

from scripts.loaded_ring_x_registration import configuration
from scripts.loaded_ring_x_spectra import (FRACTIONS,MODE_WAVELENGTH,OUTWARD,WAVES,moved_planes,
                                          peaks,spectra,straight)


class RegisteredLoadedRingTests(unittest.TestCase):
    def test_geometry_changes_only_longitudinal_subcell_or_input_waveguide(self):
        for mesh in (20,24):
            cases=[configuration(mesh,role)['geometry'] for role in ('zero','plus-half','minus-half')]
            for q,g in zip((0,.5,-.5),cases):
                self.assertEqual(q,g['ring_x_shift_cells'])
                self.assertEqual(g['pulse_end_um_c'],12/.14)
                shared=dict(g,ring_x_shift_cells=0.)
                self.assertEqual(shared,cases[0])
            top=configuration(mesh,'top-reference')['geometry']
            self.assertEqual(top['ports'],[cases[0]['ports'][i] for i in (2,3,0,1)])
            self.assertEqual(top['edge_gap_um'],.100)

    def test_chunked_dft_matches_direct_sum_at_each_basis_and_window(self):
        rng=np.random.default_rng(71);times=.2*np.arange(1,104)
        tr=rng.normal(size=(len(times),4,5,2));b=np.array([1.49,1.52,1.55,1.58,1.61])
        waves=np.linspace(1.5,1.6,59)
        normal,fixed=spectra({'time_um_c':times,'projections':tr,'projection_wavelengths_um':b},waves,True)
        for f,prop in enumerate(FRACTIONS):
            n=int(len(times)*prop)
            for j,w in enumerate(waves):
                kernel=np.exp(2j*np.pi*times[:n]/w)*.2
                for x,actual in ((w,normal[f,j]),(MODE_WAVELENGTH,fixed[f,j])):
                    k=int(np.searchsorted(b,x)-1);v=(x-b[k])/(b[k+1]-b[k])
                    value=(1-v)*tr[:n,:,k]+v*tr[:n,:,k+1]
                    np.testing.assert_allclose(actual,np.einsum('t,tpc->pc',kernel,value),rtol=2e-13,atol=2e-13)

    def test_two_independent_signed_betas_predict_transport_and_integer_translation(self):
        k=2*np.pi/WAVES;bottom=2.05*k;top=1.96*k
        low=np.tile(bottom,(3,1));hi=np.tile(top,(3,1))
        b=np.stack([low,low,hi,hi],axis=-1)
        ports=np.array([-3.875,3.875,-3.875,3.875]);common=np.sign(ports)*3.85
        p=moved_planes(low,b,ports[0],ports,common)
        at=np.exp(1j*(OUTWARD[None,None,:]*b*ports[None,None,:]-low[:,:,None]*ports[0]))
        wanted=np.exp(1j*(OUTWARD[None,None,:]*b*common[None,None,:]-low[:,:,None]*common[0]))
        np.testing.assert_allclose(p*at,wanted,atol=2e-14)
        shift=(low[:,:,None]-OUTWARD[None,None,:]*b)/24.
        np.testing.assert_allclose(shift[:,:,1],0)
        np.testing.assert_allclose(shift[:,:,2],(low+hi)/24)
        v=np.zeros((3,len(WAVES),4,2),complex);v[:,:,0,0]=1;v[:,:,1,0]=np.exp(1j*low*(ports[1]-ports[0]))
        ref=straight({'receipt':{'native_port_planes_x_um':ports},'signals':v,'neff':bottom/k})
        self.assertTrue(ref['valid'].all())
        np.testing.assert_allclose(ref['beta'],low,atol=1e-13)

    def test_peak_locator_reports_and_rejects_unsettled_maximum(self):
        p=np.zeros((3,len(WAVES),4));valid=np.ones((len(WAVES),4),bool)
        c=[1.521,1.546,1.575]
        for i in range(3):
            p[i,:,2]=sum(np.exp(-((WAVES-u)/.0005)**2) for u in c)
        first=peaks({'power':p,'power_valid':valid})
        self.assertTrue(all(x['qualified'] for x in first))
        p[0,:,2]=np.exp(-((WAVES-1.547)/.0005)**2)
        self.assertFalse(peaks({'power':p,'power_valid':valid})[1]['qualified'])

    def test_equal_phase_wavelength_follows_optical_path_and_signed_group_delay(self):
        from scripts.compare_loaded_ring_arc_phase import WAVES as waves, equivalent_phase
        k = 2*np.pi/waves
        length = np.pi*3.1
        indices = (2.4, 2.3986)
        coarse, fine = [np.exp(1j*n*k*length) for n in indices]
        usable = np.ones(len(waves), dtype=bool)
        w0 = 1.545675
        expected = 1000*w0*(indices[1]/indices[0]-1)
        for stride, origin in ((1,0), (2,0), (2,1)):
            root, reason = equivalent_phase(coarse, fine, w0, usable, stride, origin)
            self.assertEqual(reason, 'valid')
            self.assertAlmostEqual(root[0], expected, places=9)
        self.assertEqual(equivalent_phase(coarse.conj(), fine, w0, usable)[1],
                         'nonpositive_group_delay_or_unresolved_increment')
        self.assertEqual(equivalent_phase(coarse, np.exp(1j*2.42*k*length), w0, usable)[1],
                         'no_equal_phase_root_in_band')
        usable[np.argmin(abs(waves-w0))] = False
        self.assertEqual(equivalent_phase(coarse, fine, w0, usable)[1], 'local_or_winding_mask')

    def test_guided_power_budget_preserves_missing_power_and_numerical_excess(self):
        from scripts.finalize_loaded_ring_receipt import compare_budgets, power_budget
        filed = power_budget(np.sqrt([0.01,0.2,0.7,0.02]))
        local = power_budget(np.sqrt([0.02,0.3,0.5,0.03])*1j)
        delta = compare_budgets(local, filed)
        self.assertAlmostEqual(delta['drop'], -.2)
        self.assertAlmostEqual(delta['through'], .1)
        self.assertAlmostEqual(delta['uncollected'], .08)
        self.assertAlmostEqual(power_budget(np.array([0,1.01,0,0]))['uncollected'], 1-1.01**2)
