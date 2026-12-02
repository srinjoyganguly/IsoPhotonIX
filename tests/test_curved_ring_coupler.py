"""Independent port signs, physical plane registration, and calibration gating controls."""
import importlib.util
import unittest
import numpy as np

if importlib.util.find_spec("scipy") is None:
    raise unittest.SkipTest("Curved ring port calibration uses SciPy in the native worker.")

from scripts.curved_ring_coupler import BASIS,WAVES,configuration,spectrum
from scripts.curved_ring_coupler_analysis import column,retry_needed,unwrap_beta


class CurvedCouplerTests(unittest.TestCase):
    def test_mesh_planes_and_boundary_orientation(self):
        for vendor in ('lumerical','tidy3d'):
            for r in (20,24):
                cfg=configuration(vendor,r,'coupler','leg')
                g=cfg['geometry']
                for p in cfg['ports']:
                    axis=p['axis']
                    self.assertEqual(p['native_um'][axis],p['target_um'][axis])
                    self.assertGreater(p['start'][axis], round(g['pml_um']*r))
                    self.assertLess(p['start'][axis],g['shape'][axis]-round(g['pml_um']*r))
                    self.assertEqual(p['size'][axis],1)
                a,b,c,d=cfg['ports']
                self.assertEqual(a['inward_sign'],1)
                self.assertEqual(b['inward_sign'],-1)
                self.assertEqual(c['native_um'][1],.75)
                self.assertEqual(d['native_um'][1],.75)
                self.assertAlmostEqual(abs(g['bus_center_y_um'])-g['radius_um']-g['width_um'],.10)

    def test_column_normalizes_direction_and_removes_coherent_leakage(self):
        n=len(WAVES)
        for launch in ('bus','leg'):
            ref_cfg=configuration('lumerical',20,launch+'-reference',launch)
            dev_cfg=configuration('lumerical',20,'coupler',launch)
            def metadata(config):
                return dict(config=config,source_material_hash='test',source_profile_hash='test',source_neff=2.,
                    plane_material_hash=['same']*len(config['ports']),receipt_sha256='test',arrays_sha256='test',
                    sources={},versions={},device='synthetic',device_name='synthetic',wall_s=0,performance={},
                    mode_edge_fraction=[[.001]*5]*len(config['ports']))
            ref=np.zeros((n,2,2),complex); dev=np.zeros((n,4,2),complex)
            inc=0 if launch=='bus' else 1
            src=0 if launch=='bus' else 2
            length=8.5 if launch=='bus' else 1.
            stimulus=np.exp(1j*.8)*3
            ref[:,0,inc]=dev[:,src,inc]=stimulus
            ref[:,0,1-inc]=.019j*stimulus
            dev[:,src,1-inc]=(.019j+.008)*stimulus
            ref[:,1,inc]=stimulus*np.exp(2j*np.pi*2*length/WAVES)
            dev[:,3,0]=stimulus*.8j
            neff=np.full((2,len(BASIS)),2.)
            def bundle(info,fields):
                return metadata(info),fields,fields.copy(),neff
            result=column(bundle(ref_cfg,ref),bundle(dev_cfg,dev))
            back=result['channels'][launch+'_left']
            np.testing.assert_allclose(back['re'],.008,atol=1e-12)
            self.assertTrue(all(back['power_valid']))
            self.assertFalse(any(back['phase_valid']))
            np.testing.assert_allclose(result['channels']['leg_right']['im'],.8)
            np.testing.assert_allclose(result['reference_beta_rad_um'],2*np.pi*2/WAVES)
            changed=metadata(dev_cfg)
            changed['source_profile_hash']='rotated phase'
            with self.assertRaisesRegex(ValueError,'launch profiles'):
                column(bundle(ref_cfg,ref),(changed,dev,dev.copy(),neff))
            bad_phase=dev.copy();bad_phase[:,src,inc]*=np.exp(.07j)
            flagged=column(bundle(ref_cfg,ref),bundle(dev_cfg,bad_phase))
            self.assertTrue(all(flagged['channels']['leg_right']['power_valid']))
            self.assertFalse(any(flagged['channels']['leg_right']['phase_valid']))
            unsafe=dev.copy();unsafe[:,3,0]*=2
            over=column(bundle(ref_cfg,ref),bundle(dev_cfg,unsafe))
            self.assertFalse(any(over['channels']['leg_right']['power_valid']))

    def test_paired_duration_retry_uses_temporal_failures(self):
        # A small, temporally stable backward signal is below the phase floor and
        # must not spend another GPU run. A resolved but drifting return must.
        ports = ('bus_left', 'bus_right', 'leg_left', 'leg_right')
        channels = {
            p: {'strong_bins_failing_window': 0, 'appreciable_final_bins_failing_power_window': 0}
            for p in ports
        }
        col = {'channels': channels}
        self.assertFalse(retry_needed(col, 'bus'))
        channels['leg_left']['strong_bins_failing_window'] = 1
        self.assertFalse(retry_needed(col, 'bus'))
        self.assertTrue(retry_needed(col, 'leg'))
        channels['leg_left']['strong_bins_failing_window'] = 0
        channels['leg_left']['appreciable_final_bins_failing_power_window'] = 2
        self.assertTrue(retry_needed(col, 'leg'))
        channels['bus_right']['strong_bins_failing_window'] = 1
        self.assertTrue(retry_needed(col, 'bus'))

    def test_phase_branch_and_basis_interpolation(self):
        neff=np.linspace(1.8,1.7,len(WAVES)); length=12.5
        exact=2*np.pi*neff/WAVES
        result,valid,_=unwrap_beta(np.exp(1j*exact*length),neff,length)
        self.assertTrue(np.all(valid));np.testing.assert_allclose(result,exact)
        t=np.arange(1,21)*.2
        pulse=np.zeros((len(t),1,5,2));pulse[4,0,:,0]=BASIS
        trace=spectrum({'time_um_c':t,'projections':pulse})
        np.testing.assert_allclose(trace[:,0,0],.2*WAVES*np.exp(2j*np.pi*t[4]/WAVES),atol=1e-12)
        self.assertFalse(np.any(trace[:,0,1]))
