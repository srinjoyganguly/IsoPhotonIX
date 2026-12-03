"""Physical, archive-integrity and public contract tests for circular-pupil astigmatism."""
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from backend.project import normalize_project
from backend.scalar_wave import example_wave,ScalarWaveStudy
from backend.scalar_wave_model import physical
from backend.scalar_wave_results import response
from backend.scalar_wave_solver import acquire,launch
from isophotonix.wave_optics import new_wave_project


class PupilAstigmatismTests(unittest.TestCase):
    def setUp(self):
        self.cfg=example_wave('astigmatism').model_dump()

    def test_old_project_and_explicit_zero(self):
        for name in ('gaussian','circle','slit'):
            cfg=example_wave(name).model_dump()
            self.assertNotIn('aberration',cfg)
            self.assertEqual(normalize_project(cfg).compile('wave-1').model_dump(),cfg)
        self.cfg['aberration']['rms_waves']=0.
        raw=launch(self.cfg,physical(self.cfg))
        ideal=example_wave('circle').model_dump()
        for a,b in zip(raw,launch(ideal,physical(ideal)),strict=True):np.testing.assert_array_equal(a,b)
        self.assertEqual(physical(self.cfg)['fft_count'],physical(ideal)['fft_count']+2)

    def test_only_bounded_clear_focused_uniform_pupil(self):
        for mod in ({'aperture':'slit','aperture_height_um':4.},{'source_type':'gaussian','waist_um':3.},
                    {'focal_length_um':None},{'focal_length_um':10.,'distances_um':[0.,10.]},
                    {'distances_um':[0.,79.]},{'points_x':64},{'points_y':64}):
            with self.subTest(mod=mod),self.assertRaises(ValueError):
                ScalarWaveStudy.model_validate({**self.cfg,**mod})
        for ab in ({'axis_deg':181.},{'rms_waves':.301},{'kind':'defocus'},{'axis_deg':float('nan')},{'index':6}):
            with self.subTest(ab=ab),self.assertRaises(ValueError):
                ScalarWaveStudy.model_validate({**self.cfg,'aberration':{**self.cfg['aberration'],**ab}})
        combined={**self.cfg,'medium_index':3.15,'wavelength_um':.35,'focal_length_um':30.,'distances_um':[0.,30.]}
        combined['aberration']={**self.cfg['aberration'],'rms_waves':.3}
        with self.assertRaisesRegex(ValueError,'Combined lens'):physical(combined)
        combined.pop('aberration');physical(combined)

    def test_sdk_rehydrates_custom_rms_and_angle(self):
        p=new_wave_project('astigmatism',device='gpu',rms_waves=-.11,axis_deg=-70)
        cfg=p.compile('wave-1').model_dump()
        self.assertEqual(cfg['aberration'],{'kind':'primary-astigmatism','rms_waves':-.11,'axis_deg':-70.})
        self.assertEqual(cfg['device'],'gpu')
        with self.assertRaises(ValueError):new_wave_project('slit',device='cpu',rms_waves=.1)

    def test_propagated_ideal_and_integrity(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);cfg=self.cfg
            meta={**acquire(cfg,root),'config':cfg}
            mp=root/'metadata.json';mp.write_text(json.dumps(meta))
            saved=response(root,2,32)['aberration']
            self.assertTrue(saved['qualified'])
            self.assertLess(abs(saved['sampled_rms_waves']-.1),.003)
            self.assertTrue(.6<saved['on_axis_strehl']<.75)
            with np.load(root/'arrays.npz') as f:raw={k:f[k] for k in f.files}
            for name in ('ideal_focal_field','aberration_opd_waves','field_complex'):
                altered=raw[name].copy()
                if name=='field_complex':altered[2]*=-1
                else:altered[96,96]+=.01
                np.savez(root/'arrays.npz',**{**raw,name:altered})
                with self.subTest(name=name),self.assertRaises(ValueError):response(root,2,32)
            np.savez(root/'arrays.npz',**raw)
            for key in ('peak_strehl','ideal_captured_fraction','on_axis_strehl'):
                wrong=deepcopy(meta);wrong['aberration'][key]+=.001;mp.write_text(json.dumps(wrong))
                with self.subTest(key=key),self.assertRaises(ValueError):response(root,2,32)
            wrong=deepcopy(meta);wrong['planes'][2]['padded_edge_fraction']*=.75;mp.write_text(json.dumps(wrong))
            with self.assertRaisesRegex(ValueError,'sampling metrics'):response(root,2,32)

    def test_underpadded_preserves_field_and_withholds_both_ratios(self):
        self.cfg['padding_factor']=1
        with TemporaryDirectory() as tmp:
            root=Path(tmp);m={**acquire(self.cfg,root),'config':self.cfg};(root/'metadata.json').write_text(json.dumps(m))
            r=response(root,2,32);a=r['aberration']
            self.assertFalse(a['qualified']);self.assertIsNone(a['peak_strehl']);self.assertIsNone(a['on_axis_strehl'])
            self.assertGreater(np.max(np.abs(r['field_real'])),0.)
            self.assertGreater(np.max(np.abs(a['ideal_focal_real'])),0.)
