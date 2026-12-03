"""Bounded scientific and end-user regression tests for the homogeneous scalar optical bench."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
from backend.project import normalize_project
from backend.scalar_wave import example_wave, ScalarWaveStudy
from backend.scalar_wave_model import physical
from backend.scalar_wave_results import read_arrays, response
from backend.scalar_wave_solver import acquire, _solve
from backend.study_queue import make_record


class ScalarWaveTests(unittest.TestCase):
    def setUp(self):
        self.cfg = example_wave().model_dump()

    def test_canonical_presets(self):
        for kind in ('gaussian', 'circle', 'slit'):
            cfg = example_wave(kind).model_dump()
            for device in ('cpu', 'gpu'):
                cfg['device'] = device
                project = normalize_project(cfg)
                self.assertEqual(project.compile('wave-1').model_dump(), cfg)
                self.assertEqual(project.geometry['objects'], [])

    def test_unsupported_inputs(self):
        changes = [
            {'points_x': 63}, {'points_y': 0}, {'points_y': True},
            {'points_x':512, 'points_y':512, 'padding_factor':4},
            {'points_x':512,'points_y':512,'padding_factor':1,'distances_um':list(range(11))},
            {'distances_um':[0., 3., 3.]}, {'distances_um':[0., 3., 2.]},
            {'distances_um':[1., 2.]}, {'distances_um':[0., 101.]},
            {'waist_um':0.2}, {'wavelength_um':float('nan')},
            {'focal_length_um':float('inf')}, {'focal_length_um':.1}, {'source_type':'uniform','waist_um':None},
            {'device':'automatic'}, {'aperture':'circle','aperture_width_um':.05},
            {'aperture':'circle','aperture_width_um':32.}, {'aperture_width_um':8.},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                ScalarWaveStudy.model_validate({**self.cfg,**change})
        bad=deepcopy(self.cfg)
        bad['geometry']['objects']=[{'id':'must-be-simulated'}]
        with self.assertRaisesRegex(ValueError,'empty homogeneous'):
            physical(bad)

    def test_queue_reserves_fft_grid_and_device(self):
        for target in ('cpu','gpu'):
            cfg={**self.cfg,'device':target}
            with patch('backend.study_queue.implementation_id',return_value='0'*64):
                rec=make_record(json.dumps(cfg).encode(),b'{}',physical(cfg),'normal',[],0)
            r=rec['resources']
            self.assertEqual(r['fft_count'],4)
            self.assertEqual(r['cells'],256*256)
            self.assertEqual('planning_gpu_mib' in r,target=='gpu')
            self.assertNotIn('steps_per_stage',r)

    def test_signed_oblique_fourier_component_and_evanescent_decay(self):
        cfg={**self.cfg,'points_x':64,'points_y':64,'padding_factor':1,'distances_um':[0.,.3,3.]}
        cfg['geometry']['domain'].update(x=8.,y=12.)
        spec=physical(cfg)
        x=(np.arange(64)-32)*8/64;y=(np.arange(64)-32)*12/64
        X,Y=np.meshgrid(x,y)
        # Integer DFT orders include an oblique, negative-y propagating field and a decaying order.
        f1=(3/8,-2/12);f2=(18/8,2/12);k=cfg['medium_index']/cfg['wavelength_um']
        U1=np.exp(2j*np.pi*(f1[0]*X+f1[1]*Y));U2=.3j*np.exp(2j*np.pi*(f2[0]*X+f2[1]*Y))
        kz=np.sqrt(np.array([k*k-sum(v*v for v in f) for f in (f1,f2)],complex))
        with patch('backend.scalar_wave_solver.launch',return_value=(x,y,U1+U2,np.ones_like(X))):
            data,rows,_=_solve(cfg,spec,np)
        for z,u,row in zip(cfg['distances_um'],data['field_complex'],rows,strict=True):
            reference=U1*np.exp(2j*np.pi*kz[0]*z)+U2*np.exp(2j*np.pi*kz[1]*z)
            np.testing.assert_allclose(u,reference,rtol=2e-13,atol=2e-13)
            self.assertAlmostEqual(row['axial_scalar_flux'],96*kz[0].real/k,places=10)
            self.assertAlmostEqual(row['full_integrated_intensity'],96*(1+.09*np.exp(-4*np.pi*kz[1].imag*z)),places=10)

    def test_grazing_mode_has_zero_axial_flux_and_unresolved_phase_slope(self):
        cfg={**self.cfg,'wavelength_um':1.,'points_x':64,'points_y':64,'padding_factor':1,'distances_um':[0.,1.]}
        cfg['geometry']['domain'].update(x=8.,y=8.)
        spec=physical(cfg);x=(np.arange(64)-32)/8
        X,Y=np.meshgrid(x,x)
        # An exact grazing kx=1 order retains phase and contributes no axial flux.
        source=1+.5*np.exp(2j*np.pi*X)
        with patch('backend.scalar_wave_solver.launch',return_value=(x,x,source,np.ones_like(Y))):
            data,rows,_=_solve(cfg,spec,np)
        self.assertLess(rows[1]['evanescent_spectral_fraction'],1e-20)
        self.assertAlmostEqual(rows[1]['undersampled_transfer_fraction'],.2)
        self.assertAlmostEqual(rows[1]['axial_scalar_flux'],64.)
        np.testing.assert_allclose(data['field_complex'][1],source,atol=2e-13)

    def test_reader_masks_and_real_axes(self):
        with tempfile.TemporaryDirectory() as scratch:
            d=Path(scratch)
            meta={**acquire(self.cfg,d),'config':self.cfg}
            (d/'metadata.json').write_text(json.dumps(meta))
            r=response(d,3,32,expected_config=self.cfg)
            for axis in ('x','y'):
                v=np.asarray(r[axis+'_um'])
                self.assertIn(0.,v)
                self.assertEqual(v[0],-16.)
                self.assertEqual(v[-1],15.75)
                self.assertTrue((np.diff(v)>0).all())
                self.assertLessEqual(len(v),32)
            self.assertTrue(r['summary']['qualified'])
            self.assertFalse(response(d,0,32)['phase_valid'][0][0])
            for i,k in [(1,'relative_axial_flux_drift'),(2,'axial_scalar_flux'),(3,'full_integrated_intensity')]:
                bad=deepcopy(meta);bad['planes'][i][k]+=.1
                with self.subTest(k=k),self.assertRaises(ValueError):read_arrays(d,self.cfg,bad)
            for bad in ({**meta,'device':'gpu'},{**meta,'actual_device':'unverified'}):
                with self.assertRaises(ValueError):read_arrays(d,self.cfg,bad)
            with np.load(d/'arrays.npz') as data:
                changed={n:data[n] for n in data.files}
            changed['phase_valid'][0,0,0]=True
            np.savez(d/'arrays.npz',**changed)
            with self.assertRaisesRegex(ValueError,'mask'):read_arrays(d,self.cfg,meta)

    def test_wrap_marks_all_phase_unknown(self):
        cfg={**self.cfg,'padding_factor':1,'distances_um':[0.,400.]}
        cfg['geometry']['domain'].update(x=16.,y=16.,z=500.)
        data,rows,_=_solve(cfg,physical(cfg),np)
        self.assertTrue(rows[0]['qualified'])
        self.assertFalse(rows[1]['qualified'])
        self.assertFalse(data['phase_valid'][1].any())
        self.assertGreater(rows[1]['padded_edge_fraction'],.01)


if __name__=='__main__':
    unittest.main()
