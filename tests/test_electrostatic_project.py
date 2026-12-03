"""Exercise editable geometry, explicit worker selection and signed physical measurements."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from backend.electrostatic_model import physical
from backend.electrostatic_project import ElectrostaticStudy, example_capacitance
from backend.electrostatic_results import FIELDS, acquire, read_arrays, response
from backend.project import normalize_project
from backend.solver_environment import solver_interpreter
from backend.study3d import parse_study
from backend.study_queue import make_record


class StaticProject(unittest.TestCase):
    def setUp(self):
        self.settings = example_capacitance().model_dump()

    def test_normal_project_round_trip_and_spatial_origin(self):
        project = normalize_project(self.settings)
        self.assertEqual(project.compile().model_dump(), self.settings)
        self.assertEqual(parse_study(self.settings).model_dump(), self.settings)
        self.assertEqual(normalize_project(project.model_dump()).compile().model_dump(), self.settings)
        physics = physical(self.settings)
        self.assertEqual(physics['rectangles'], [{'y_min_um':-1., 'y_max_um':.5, 'z_min_um':.5, 'z_max_um':1.25, 'epsilon_r':4.}])

    def test_static_material_excludes_optical_index(self):
        config = copy.deepcopy(self.settings)
        config['geometry']['objects'][0]['refractive_index'] = 4.2
        config['geometry']['materials'][0]['n'] = 4.2
        self.assertEqual(physical(parse_study(config).model_dump()), physical(self.settings))
        del config['static_epsilon_by_id'][next(iter(config['static_epsilon_by_id']))]
        with self.assertRaisesRegex(ValueError, 'permittivity to every solid'):
            parse_study(config)

    def test_admission_rejects_invalid_mesh_axis_voltage_and_placement(self):
        for update in [{'ny':63}, {'top_V':0.}, {'top_V':float('nan')}, {'device':'gpu'}, {'solver':'meep'}, {'nz':1024}]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                parse_study({**self.settings, **update})
        for group, key, value in [('position','x',.1), ('size','x',2.), (None,'rotation_deg',30.)]:
            config = copy.deepcopy(self.settings)
            solid = config['geometry']['objects'][0]
            (solid[group] if group else solid)[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                ElectrostaticStudy.model_validate(config)

    def test_estimate_and_cpu_only_explicit_selection(self):
        plan = example_capacitance().layout()
        record = make_record(json.dumps(self.settings).encode(), b'{}', plan, 'normal', [], 1)
        resources = record['resources']
        self.assertEqual(resources['ny'] * resources['nz'], resources['cells'])
        self.assertNotIn('planning_gpu_mib', resources)
        with patch.dict(os.environ, {'ISOPHOTONIX_ELECTROSTATIC_PYTHON':'/chosen/native'}):
            self.assertEqual(solver_interpreter('electrostatic-fvm', 'cpu', Path('.')), '/chosen/native')
            for target in (None, 'gpu'):
                with self.assertRaises(ValueError):
                    solver_interpreter('electrostatic-fvm', target, Path('.'))


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'requires native SciPy')
class StaticAcquisition(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.config = example_capacitance().model_dump()
        self.meta = acquire(self.config, self.folder)
        self.meta.update(config=self.config, requested_device='cpu', requested_solver='electrostatic-fvm')
        for name, value in [('config.json', self.config), ('metadata.json', self.meta)]:
            (self.folder/name).write_text(json.dumps(value))

    def test_actual_native_shapes_limits_and_inverse_bias(self):
        arrays = read_arrays(self.folder, self.config, self.meta)
        for key, unit in FIELDS.items():
            reply = response(self.folder, key, 8, expected_config=self.config)
            self.assertEqual(reply['units'], unit)
            self.assertEqual(np.shape(reply['values']), (8, 8))
            self.assertEqual(reply['range'], [arrays[key].min(), arrays[key].max()])
        reverse = {**self.config, 'top_V':-1., 'bottom_V':1.}
        dest = self.folder/'reversed'
        dest.mkdir()
        meta = acquire(reverse, dest)
        reverse_data = read_arrays(dest, reverse, dict(meta, config=reverse))
        self.assertAlmostEqual(meta['capacitance']['capacitance_F_per_m']*1e12,
                               self.meta['capacitance']['capacitance_F_per_m']*1e12, places=12)
        np.testing.assert_allclose(reverse_data['potential_V'], 1.-2.*arrays['potential_V'], atol=1e-14)
        np.testing.assert_allclose(reverse_data['Ez_V_per_m'], -2.*arrays['Ez_V_per_m'], rtol=1e-14)
        self.assertGreater(meta['capacitance']['bottom_charge_C_per_m'], 0.)

    def test_conflicting_source_target_units_grid_and_capacitance_are_refused(self):
        for changed in [{'device':'gpu'}, {'requested_device':'gpu'}, {'precision':'float32'}, {'field_units':'mV'},
                        {'source':{'top_V':10., 'bottom_V':0.}},
                        {'capacitance':dict(self.meta['capacitance'],ny=4)},
                        {'capacitance':dict(self.meta['capacitance'],energy_J_per_m=-2.)}]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                read_arrays(self.folder, self.config, {**self.meta, **changed})
        with self.assertRaisesRegex(ValueError, 'selected acquisition'):
            response(self.folder, expected_config={**self.config, 'top_V':2.})

    def test_reject_false_conservation_even_with_valid_fields_and_sums(self):
        for name,value in [('gauss_residual_relative',-1.),('charge_imbalance_relative',200.),
                           ('max_cell_net_flux_C_per_m',1e10),('cell_residual_relative_to_local_diagonal',None),
                           ('capacitance_difference_relative',9e-9)]:
            altered=copy.deepcopy(self.meta)
            altered['capacitance'][name]=value
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'conservation diagnostics'):
                read_arrays(self.folder,self.config,altered)

    def test_field_corruption_rejected_even_with_recomputed_hash(self):
        path = self.folder/'arrays.npz'
        with np.load(path) as source:
            arrays = dict(source)
        arrays['Dz_faces_C_per_m2'][12,8] *= -1.
        np.savez_compressed(path, **arrays)
        meta = dict(self.meta, array_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, 'displacement flux'):
            read_arrays(self.folder, self.config, meta)
