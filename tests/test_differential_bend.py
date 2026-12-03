"""Geometrical and algebraic invariants of the differential arc measurement."""
import unittest

import numpy as np

from scripts.differential_bend import VENDORS, configuration, planar, terminal_decay
from scripts.differential_bend_analysis import WAVES, extra_delay, guided_beta


class DifferentialBendTests(unittest.TestCase):
    def test_exact_sector_plus_two_tangent_areas_at_native_stagger(self):
        for vendor,(radius,width,_,_) in VENDORS.items():
            for mesh in (20,24):
                for angle in (90,270):
                    g=configuration(vendor,mesh,angle,'arc','moved')['geometry']
                    for offset in ((.5,0),(0,.5),(0,0)):
                        x,y=[o+(np.arange(n)+a)/mesh for o,n,a in zip(g['origin_um'],g['shape'],offset)]
                        fill,_,_=planar(x,y,1/mesh,g)
                        target=(radius*np.deg2rad(angle)+2*g['terminal_end_um'])*width
                        self.assertAlmostEqual(fill.sum()/mesh**2,target,places=7)
                        self.assertTrue(np.all((fill>=0)&(fill<=1)))

    def test_passive_terminal_update_and_primary_monitor_clearance(self):
        for vendor in VENDORS:
            for mesh in (20,24):
                for angle in (90,270):
                    cfg=configuration(vendor,mesh,angle,'arc','nominal')
                    g=cfg['geometry']; factor=terminal_decay(g,.02)
                    self.assertTrue(np.all((factor>0)&(factor<=1)))
                    self.assertLess(factor.min(),.99)
                    for p in cfg['ports']:
                        start=np.array(p['start'])-1; stop=np.array(p['start'])+np.array(p['size'])+1
                        # Transverse aperture with its one-cell interpolation halo clears exterior PML.
                        for axis in range(3):
                            if axis!=p['axis']:
                                gap=min(start[axis],g['shape'][axis]-stop[axis])/mesh-g['pml_um']
                                self.assertGreaterEqual(gap,.45-1e-9)
                        np.testing.assert_array_equal(factor[start[0]:stop[0],start[1]:stop[1]],1.)

    def test_phase_and_delay_sign_do_not_depend_on_wavelength_order(self):
        length=np.pi*3.1
        k=2*np.pi/WAVES
        beta=2.41*k+.03
        t=np.exp(1j*beta*length)
        np.testing.assert_allclose(guided_beta(t,WAVES,2.41,length),beta,rtol=1e-14)
        self.assertAlmostEqual(extra_delay(t),2.41*length,places=8)
        self.assertAlmostEqual(extra_delay(t.conj()),-2.41*length,places=8)
        # Mutually consistent positive/negative lab gauges cancel in the transported ratio.
        short=-np.exp(1j*beta*length/2);long=-np.exp(1j*beta*3*length/2)
        np.testing.assert_allclose(long/short,t,rtol=1e-12)

class GaussianTailTests(unittest.TestCase):
    def test_full_tail_is_opt_in_and_keeps_the_registered_spatial_fixture(self):
        import sys
        from unittest.mock import Mock,patch
        from scripts import differential_bend_source as corrected
        from pathlib import Path

        fake=Mock()
        with patch.dict(sys.modules, {'scripts.curved_ring_coupler':fake}):
            corrected.run('lumerical',20,270,'x','nominal',1,Path('.'))
        config=fake.acquire_config.call_args.args[0]
        historical=configuration('lumerical',20,270,'x','nominal')
        self.assertNotIn('pulse_end_um_c',historical)
        self.assertEqual(config['geometry'],historical['geometry'])
        self.assertEqual(config['ports'],historical['ports'])
        self.assertEqual(config['duration_um_c'],historical['duration_um_c'])
        self.assertAlmostEqual(config['pulse_end_um_c'],12/.14)
        self.assertIs(fake.acquire_config.call_args.kwargs['waveform_probe'],corrected.native_waveform)

    def test_six_sigma_center_explains_old_residual_at_gate(self):
        # In c*time units the installed spectrum width corresponds to sigma=1/0.14 um.
        sigma=1/.14;dt=.99*.05/np.sqrt(3)
        t=np.arange(0,12*sigma+dt,dt)
        envelope=np.exp(-.5*((t-6*sigma)/sigma)**2)
        carrier=envelope*np.cos(2*np.pi*t/1.55)
        source_integrals=[]
        for cutoff in (8,12):
            samples=t<=cutoff*sigma
            dc=abs(np.sum(carrier[samples]))
            optical=abs(np.sum(carrier[samples]*np.exp(2j*np.pi*t[samples]/1.55)))
            source_integrals.append(dc/optical)
        self.assertGreater(source_integrals[0],1e-3)
        self.assertLess(source_integrals[1],1e-7)


class FullLoopSensitivityTests(unittest.TestCase):
    def test_measured_group_delay_and_signed_unfitted_contributions(self):
        from scripts.differential_bend_resonance import resonance_sensitivity
        waves=np.array([1.55]);length=np.pi*3.1
        cases={}
        for mesh,shift in ((20,0.),(24,1.)):
            for terminal in ('nominal','moved'):
                sample={'ratio':np.exp(1j*np.array([.05*shift])),
                        'straight_beta':np.array([1.+.3*shift/length]),'delay_um_c':42.}
                cases['demo',mesh,terminal]={'window_samples':[sample]*3,'native_initial_windows':[sample]*3,
                                            'conditional_branch':np.array([True]),'winding':np.array([0])}
        row=resonance_sensitivity('demo',3.1,cases,[0],waves,np.array([True]),np.array([True]))['rows'][0]
        expected={'total':.1,'straight':.6,'curvature_excess':-.5}
        for k,x in expected.items():
            np.testing.assert_allclose(row['signed_24_minus_20_full_ring_delta_ranges_rad'][k],[x,x],atol=1e-12)
            d=1000*1.55**2*x/(2*np.pi*84.)
            np.testing.assert_allclose(row['signed_first_order_resonance_displacement_nm_ranges'][k],[d,d],atol=1e-12)
        self.assertTrue(row['local_and_conditional_order_checks'])


class DifferentialDelaySecantTests(unittest.TestCase):
    def test_endpoint_delay_recovers_signed_wrapped_linear_phase(self):
        from scripts.differential_bend_resonance import secant_delays
        waves=np.linspace(1.545,1.555,21)
        tau_half=67.
        q=np.exp(1j*(2*np.pi/waves*tau_half+1.9))
        result=secant_delays(waves,1.55,q)
        self.assertEqual(len(result),2)
        np.testing.assert_allclose(list(result.values()),2*tau_half,atol=2e-10)
