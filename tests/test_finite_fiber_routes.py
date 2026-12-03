import base64
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from unittest.mock import patch

from backend.calibrations import Calibration, create_bundle, grating_research_routes
from scripts.calibrate_finite_grating import memory_profile_name, settings

ROOT=Path(__file__).resolve().parents[1]
VERIFY=ROOT/'docs/verification'


class MeasuredGratingRoutes(unittest.TestCase):
    def test_each_exported_research_route_selects_the_recorded_physics(self):
        routes=grating_research_routes()
        self.assertTrue(routes)
        for r in routes:
            with self.subTest(route=(r['geometry'],r['material'],r['resolution'])):
                proof=json.loads((VERIFY/r['proof']).read_text())
                native=next(c for c in proof['cases'] if c['arrays_sha256']==r['arrays_sha256'])
                self.assertEqual((r['geometry'],r['material'],r['resolution']),(native['geometry'],native['material'],native['mesh']))
                self.assertTrue(all(native['valid_bins']))
                measured=r['measured']
                self.assertEqual(measured['local_power'],[v[1] for v in native['native_S11_S21_power']])
                ports = measured['ports']
                self.assertEqual(ports['real'],native['native_S11_S21_real'])
                self.assertEqual(ports['imag'],native['native_S11_S21_imag'])
                for i,mask in enumerate(native['phase_qualified']):
                    for j,qualified in enumerate(mask):
                        z=complex(ports['real'][i][j],ports['imag'][i][j])
                        if qualified and abs(z)>=.02 and native['valid_bins'][i] and (j==1 or native['return_time_windows']):
                            self.assertAlmostEqual(ports['phase_rad'][i][j],math.atan2(z.imag,z.real))
                        else:
                            self.assertIsNone(ports['phase_rad'][i][j])
                self.assertEqual(measured['vendor_power'],native['vendor_S21_power'])
                self.assertEqual(measured['steps'],[native['stages'][k]['steps'] for k in ('reference','device')])
                crop=measured['field_crop']
                self.assertEqual(crop['source_arrays_sha256'],r['arrays_sha256'])
                raw=base64.b64decode(crop['payload'],validate=True)
                self.assertEqual(hashlib.sha256(raw).hexdigest(),crop['sample_sha256'])
                self.assertEqual(len(raw),4*len(crop['horizontal_um'])*len(crop['vertical_um']))
                self.assertEqual((crop['component'],crop['sample_y_um'],crop['wavelength_um']),('Re(Ey)',0.,1.55))
                if r['geometry']=='tidy3d':
                    self.assertIsNone(measured['vendor_guide_increment_rms_rad'])
                if measured['mesh_pair']:
                    self.assertLess(measured['mesh_pair']['coarse'],r['resolution'])
                    self.assertEqual(len(measured['mesh_pair']['reflection_pass']),len(native['wavelength_um']))
                self.assertTrue(all(s['settled'] and s['cuda_event_elapsed_seconds']>0 and s['steps']>0
                                    for s in native['stages'].values()))
                model=settings(r['geometry'],r['resolution'],r['material'],grating_domain=r['domain'],resolve_weak_return=True)
                config=Calibration(case='grating-3d',solver='fdtdx',device='gpu',geometry_3d=r['geometry'],
                                   grating_domain=r['domain'],grating_material_model=r['material'],resolution=r['resolution'])
                self.assertTrue(config.grating_resolve_return)
                with TemporaryDirectory() as scratch:
                    folder=Path(scratch)/'program';create_bundle(config,folder)
                    manifest=json.loads((folder/'manifest.json').read_text())
                    self.assertIn('--resolve-weak-return',manifest['arguments'])
                    self.assertIn('--on-demand-memory',manifest['arguments'])
                    if r['memory_profile']:
                        self.assertEqual(r['memory_profile'],memory_profile_name(model))
                        self.assertTrue((folder/'source/docs/verification'/r['memory_profile']).is_file())
                    if r['material']=='residual-and-tooth-depth':
                        self.assertTrue((folder/'source/scripts/grating_tooth_depth.py').is_file())
                    if r['material'] in ('residual-depth-only','residual-and-tooth-depth'):
                        self.assertTrue((folder/'source/scripts/grating_residual_depth.py').is_file())

    def test_center_detector_maps_old_and_corrected_x_axes_to_the_same_field(self):
        from backend.calibration_fields import field_plane
        with TemporaryDirectory() as temporary:
            archive=Path(temporary)/'arrays.npz'
            raw=np.arange(6*3*4,dtype=np.float32).reshape(6,3,4).astype(np.complex64)
            x,z=np.arange(5)/2,np.arange(6)/2
            np.savez(archive,dev_center_fields=raw,dev_grid_x_um=x,dev_grid_z_um=z)
            descriptor=dict(array='dev_center_fields',index=[1],axis_order='xy',horizontal_axis='x',vertical_axis='z',
                            vertical_um=z[1:-1],horizontal_um=x[1:-1],component='Ey',description='Real Ey.')
            r=dict(case_id='finite-grating-3d',stages={'device':{'pml_cells':1}},settings={'resolution':2},field_preview=descriptor)
            old=field_plane(r,archive)
            descriptor['horizontal_um']=x[1:-1]-.25
            self.assertEqual(old,field_plane(r,archive))
            np.testing.assert_array_equal(old['values'],raw[1].real.T)
            np.testing.assert_array_equal(old['horizontal_um'],descriptor['horizontal_um'])
            descriptor['horizontal_um']=x[1:-1]+.1
            with self.assertRaisesRegex(ValueError,'Yee lattice'):
                field_plane(r,archive)

    @patch.dict('os.environ',{'XLA_PYTHON_CLIENT_ALLOCATOR':'platform'})
    def test_memory_baseline_keeps_measured_reserve_and_geometry(self):
        from scripts.plan_grating_memory import measured_baseline
        model=settings('tidy3d',16,'direct-yee',grating_domain='mirror-y')
        proof=measured_baseline(model,15000)
        self.assertEqual(proof['receipt'],'finite-fiber-tidy-direct.json')
        with self.assertRaisesRegex(ValueError,'MiB free'):
            measured_baseline(model,3000)
        with self.assertRaisesRegex(ValueError,'matching grating'):
            measured_baseline(dict(model,grating_domain='full'),15000)
        with self.assertRaisesRegex(ValueError,'matching grating'):
            measured_baseline(dict(model,resolution=13),15000)

    def test_intermediate_mesh_is_scoped_to_the_registered_research_case(self):
        m = settings('tidy3d', 17, 'direct-yee', grating_domain='mirror-y', resolve_weak_return=True)
        self.assertEqual(m['grating_allocator'], 'platform')
        for geometry, material, domain in (
            ('tidy3d', 'direct-yee', 'full'),
            ('tidy3d', 'volume-average', 'mirror-y'),
            ('lumerical', 'direct-yee', 'mirror-y'),
        ):
            with self.subTest(geometry=geometry, material=material, domain=domain):
                with self.assertRaises(ValueError):
                    settings(geometry, 17, material, grating_domain=domain)

    def test_unmeasured_full_width_direct_route_remains_unavailable(self):
        with self.assertRaises(ValueError):
            Calibration(case='grating-3d',solver='fdtdx',device='gpu',geometry_3d='tidy3d',
                        grating_domain='full',grating_material_model='direct-yee',resolution=16)
