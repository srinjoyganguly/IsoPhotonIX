"""Native scientific checks for the matched straight-guide registration fixture."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'Uses the existing native FDTDX analysis environment.')
class RegistrationTests(unittest.TestCase):
    def test_same_longitudinal_planes_and_rotated_physical_aperture(self):
        from scripts.straight_registration import configuration
        for mesh in (20,24):
            for axis,dimension in [('x',0),('y',1)]:
                config=configuration('tidy3d',mesh,axis,.25)
                geo=config['geometry']
                for plane,x in zip(config['ports'],(-1.,0.,1.)):
                    point=np.array(geo['origin_um'])+(np.array(plane['start'])+np.array(plane['size'])//2)/mesh
                    np.testing.assert_allclose(point,plane['native_um'],atol=1e-13)
                    self.assertAlmostEqual(point[dimension],x)
                    self.assertEqual(np.prod(plane['size']),4*mesh**2)
                    self.assertEqual(plane['inward_sign'],1)

    def test_strip_matches_archived_ring_bus_reference_operator(self):
        from scripts.straight_registration import configuration,straight_inverse
        from scripts.isolated_ring_bend_material import half_ring_inverse
        for vendor in ('lumerical','tidy3d'):
            for q in (0.,.25,.5):
                mesh=20
                gx=configuration(vendor,mesh,'x',q)['geometry']
                gx=dict(gx,shape=(8,42,42),origin_um=(-.2,-1.05,-1.05))
                center=-gx['radius_um']-gx['width_um']-.1
                archived=dict(gx,edge_gap_um=.1,origin_um=(-.2,-1.05+center-q/mesh,-1.05))
                current=straight_inverse(gx,'bus-reference')
                np.testing.assert_allclose(current,half_ring_inverse(archived,'bus-reference'),atol=2e-7,rtol=0)
                gy=dict(gx,axis=1,shape=(42,8,42),origin_um=(-1.05,-.2,-1.05))
                rotated=straight_inverse(gy,'leg-reference')
                np.testing.assert_array_equal(current[[0,4,8]],rotated[[4,0,8]].swapaxes(1,2))
                assert np.all(current[[1,2,3,5,6,7]]==0)

    def test_branch_resolution_and_signed_forward_phase(self):
        from scripts.straight_registration_analysis import interval_indices
        for index in (1.91,2.32):
            wavelength=1.55
            xyz=np.array([-1.,0.,1.])
            p=1.37*np.exp(1j*(2*np.pi*index*xyz/wavelength+.7))
            field=np.stack((p,.003*p),axis=-1)
            r=interval_indices(field,index-.015,wavelength,xyz)
            np.testing.assert_allclose(r['indices'],index)
            np.testing.assert_allclose(r['power'],1.)
            np.testing.assert_allclose(r['backward_to_forward_power'],.003**2)
            with self.assertRaises(ValueError):
                interval_indices(field,index,wavelength,[1,1,2])

    def test_native_frequency_projection_and_corrupted_samples(self):
        from scripts.straight_registration_analysis import project
        wavelengths=np.array([1.5483870967741937,1.55])
        t=.08*np.arange(1,401)
        traces=np.random.default_rng(92).normal(size=(len(t),3,2,2))
        measured=project(traces,t,wavelengths,.8)
        for i,w in enumerate(wavelengths):
            expected=np.apply_along_axis(lambda a: .08*np.dot(a,np.cos(2*np.pi*t[:320]/w)+
                 1j*np.sin(2*np.pi*t[:320]/w)),0,traces[:320,:,i,:])
            np.testing.assert_allclose(measured[i],expected,rtol=1e-12,atol=1e-12)
        bad=t.copy();bad[100]=bad[99]
        with self.assertRaises(ValueError):
            project(traces,bad,wavelengths,1.)
        with self.assertRaises(ValueError):
            project(traces*0,t,wavelengths,1.)

    def test_historical_negative_y_sign_preserves_material_and_port_orientation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json
        from scripts import straight_registration_historical as bridge
        from scripts import curved_ring_coupler as historical
        from scripts.calibrate_layout_ports3d import frame
        from scripts.calibrate_loaded_ring3d import fingerprint
        from scripts.isolated_ring_bend_material import half_ring_inverse

        cfg=historical.configuration('lumerical',24,'leg-reference','leg')
        g=cfg['geometry'];ref=cfg['ports'][0]
        # Retain the old input modal aperture without allocating the full archived domain.
        center=ref['native_um'][0]; shape=(ref['size'][0],1,ref['size'][2])
        small=dict(g,shape=shape,origin_um=(center-g['aperture_um']/2,0.,-g['aperture_um']/2))
        inverse=half_ring_inverse(small,'leg-reference')
        digest=fingerprint(frame(inverse[[0,4,8]],1))
        with TemporaryDirectory() as directory:
            raw=Path(directory)
            f=raw/'lumerical-r24-leg-reference-leg.json'
            f.write_text(json.dumps(dict(config=cfg,plane_material_hash=[digest,digest])))
            _,_,new=bridge.bridge_case(raw,('lumerical',24,'y'))
            self.assertAlmostEqual(new['geometry']['transverse_offset_cells'],-.4)
            self.assertEqual([p['native_um'][1] for p in new['ports']],[1,0,-1])
            self.assertEqual(new['ports'][0]['inward_sign'],-1)
            f.write_text(json.dumps(dict(config=cfg,plane_material_hash=['changed'])))
            with self.assertRaisesRegex(ValueError,'tensor match'):
                bridge.bridge_case(raw,('lumerical',24,'y'))

    def test_archived_acquisition_entry_keeps_original_geometry(self):
        from scripts import curved_ring_coupler as historical
        with patch.object(historical,'acquire_config') as native:
            historical.acquire('lumerical',24,'coupler','bus','test-output',duration_scale=2)
        cfg,stem,path,material=native.call_args.args
        old=historical.configuration('lumerical',24,'coupler','bus')
        old['duration_um_c']*=2
        self.assertEqual(cfg,old)
        self.assertIs(material,historical.half_ring_inverse)
        self.assertEqual((stem,path),('lumerical-r24-coupler-bus','test-output'))


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'Requires native FDTDX analysis imports.')
class DispersionControls(unittest.TestCase):
    def test_vacuum_plane_wave_yee_limit_and_invalid_branch(self):
        from scripts.check_straight_registration_dispersion import discrete_index, effective_frequency, LIGHT
        # In a 1D Yee vacuum at its exact Courant limit, omega and beta take
        # matching finite differences. The longitudinal phase index is one.
        wavelength=1.55;dx=.05;dt=dx*1e-6/LIGHT
        fh=effective_frequency(wavelength,dt)
        self.assertAlmostEqual(discrete_index(wavelength,dx,fh,1.),1.,places=13)
        with self.assertRaises(ValueError):
            discrete_index(wavelength,2.,fh,2.)
        with self.assertRaises(ValueError):
            effective_frequency(wavelength,1e-11)


if __name__=='__main__':
    unittest.main()
