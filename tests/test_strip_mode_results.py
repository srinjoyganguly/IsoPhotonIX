"""Exercise the public reader on native solver files, including coherent but false metadata."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from backend.strip_mode_results import read_fields, response
from backend.strip_mode_solver import acquire
try:
    from .test_strip_mode_solver import configuration
except ImportError:
    from test_strip_mode_solver import configuration


@unittest.skipUnless(importlib.util.find_spec('meep') is not None,'Registered native Meep/MPB CPU required')
class NativeStripReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.folder=Path(cls.temp.name)/'actual';cls.config=configuration()
        cls.meta=acquire(cls.config,cls.folder);cls.meta['config']=cls.config
        (cls.folder/'metadata.json').write_text(json.dumps(cls.meta))
        with np.load(cls.folder/'arrays.npz',allow_pickle=False) as a:cls.fields=dict(a)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_returns_correct_physical_component_orientation_and_signed_power(self):
        for quantity,raw in [('Ey_imag',self.fields['electric'][1].imag),('Hx_real',self.fields['magnetic'][0].real),
                             ('Dz_real',self.fields['displacement'][2].real),('power_x',self.fields['power_x'])]:
            with self.subTest(quantity=quantity):
                result=response(self.folder,self.config,quantity)
                self.assertEqual(result['display_order'],'z,y')
                np.testing.assert_allclose(result['field'],raw.T)
                self.assertEqual(result['y_um'],self.fields['y_um'].tolist())
                self.assertEqual(result['z_um'],self.fields['z_um'].tolist())

    def test_inconsistent_area_direction_points_and_qualification_are_rejected(self):
        for label,change in [
            ('normalized power',lambda m:m['metrics'].update(power_integral=2.)),
            ('physical target',lambda m:m.update(actual_device='cuda:0')),
            ('fabricated group velocity',lambda m:m['metrics'].update(native_group_velocity_over_c=-.2)),
            ('near-field position',lambda m:m['point_samples']['core_interior'].update(position_um=[0.,0.])),
            ('false qualification',lambda m:m['metrics'].update(qualified=False,qualification_reasons=['manual'])),
        ]:
            with self.subTest(label=label),self.assertRaises(ValueError):
                meta=copy.deepcopy(self.meta);change(meta);read_fields(self.folder,self.config,meta)

    def test_jointly_forged_effective_index_and_beta_rejected_by_independent_maxwell_projection(self):
        meta=copy.deepcopy(self.meta)
        meta['metrics']['n_eff']*=1.03;meta['metrics']['beta_rad_per_um']*=1.03
        with self.assertRaisesRegex(ValueError,'curl equation'):
            read_fields(self.folder,self.config,meta)

    def test_corrupt_raw_only_fields_and_materials_rejected_outside_point_monitors(self):
        original=self.fields
        for key,index,new_value in [('epsilon',(2,2),self.config['cladding_index']**2+.1),
                                    ('displacement',(2,17,23),10+3j),('power_x',(20,8),-0.1),
                                    ('y_um',(1,),12.)]:
            with self.subTest(key=key),tempfile.TemporaryDirectory() as temp:
                arrays={**original,key:original[key].copy()};arrays[key][index]=new_value
                np.savez_compressed(Path(temp)/'arrays.npz',**arrays)
                with self.assertRaises(ValueError):read_fields(temp,self.config,self.meta)

    def test_real_underconfined_mode_remains_readable_with_its_failed_gate(self):
        cfg=configuration();cfg['family']='quasi-TM';cfg['geometry']['domain'].update(y=1.4,z=1.4)
        with tempfile.TemporaryDirectory() as tmp:
            m=acquire(cfg,tmp);m['config']=cfg
            self.assertFalse(m['metrics']['qualified'])
            self.assertIn('low_supercell_edge_intensity',m['metrics']['qualification_reasons'])
            read_fields(tmp,cfg,m)
            bad=copy.deepcopy(m);bad['metrics'].update(qualified=True,qualification_reasons=[])
            with self.assertRaises(ValueError):read_fields(tmp,cfg,bad)
