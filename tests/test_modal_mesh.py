import copy
import unittest
from unittest.mock import patch

import numpy as np

from backend.modal_mesh import compare_modal_meshes, mesh_plan, _compare_pair
from backend.ports3d import example_ports3d
from backend.project import normalize_project


class ModalMeshTests(unittest.TestCase):
    def setUp(self):
        self.project = normalize_project(example_ports3d().model_dump()).model_dump()
        self.study = self.project['studies'][0]['id']

    def test_plan_changing_only_resolution_preserves_project(self):
        original = copy.deepcopy(self.project)
        plan = mesh_plan(self.project, self.study, [14, 16, 18])
        self.assertEqual(self.project, original)
        self.assertEqual(len({case['config_sha256'] for case in plan['cases']}), 3)
        for case in plan['cases']:
            self.assertEqual(case['estimate']['stage_count'], 4)
            copy_case = copy.deepcopy(case['project'])
            copy_case['studies'][0]['settings']['resolution'] = original['studies'][0]['settings']['resolution']
            self.assertEqual(copy_case, original)
        self.assertGreater(plan['maximum_total_cell_updates'], 0)

    def test_plan_validates_every_case_before_returning(self):
        for values in ([16], [16, 16], [18, 16], [16, True], [16, 2], [16, 24], [16.0, 20]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                mesh_plan(self.project, self.study, values)

    def fake_run(self, mesh, values, mask=(True, True), coordinates=(-1.75, 1.75)):
        s = np.ones((2,2,2), dtype=complex)
        s[:,0,0] = values
        return {'physics': {'x': 3}, 'method': {'gauge': 'test'}, 's': s, 'wavelength': [1.5, 1.55],
                'valid': np.array(mask), 'info': {'resolution': mesh, 'physical_coordinates': {'port_planes_um': coordinates}}}

    def test_wrapped_phase_and_indeterminate_mask(self):
        a = self.fake_run(16, [np.exp(3.13j), 1e-4])
        b = self.fake_run(18, [np.exp(-3.13j), -1e-4])
        v = _compare_pair(a, b)
        self.assertAlmostEqual(v['entries']['S11']['phase_fine_minus_coarse_rad'][0], 2*np.pi-6.26)
        self.assertIsNone(v['entries']['S11']['phase_fine_minus_coarse_rad'][1])
        self.assertEqual(v['outcome'], 'inconclusive')
        self.assertEqual(v['power'], {'pass':8,'fail':0,'unresolved':0})
        b['valid'][0] = False
        self.assertIsNone(_compare_pair(a,b)['entries']['S21']['power_fine_minus_coarse'][0])

    def test_moved_monitor_prevents_unmatched_comparison(self):
        a = self.fake_run(16,[.5,.5])
        b = self.fake_run(18,[.5,.5], coordinates=(-1.72,1.75))
        v = _compare_pair(a,b)
        self.assertFalse(v['matched_planes'])
        self.assertEqual(v['outcome'],'inconclusive')
        self.assertEqual(v['differing_physical_controls'],['port_planes_um'])
        self.assertEqual(v['power']['unresolved'],8)

    def test_baseline_mismatch_is_rejected(self):
        a = self.fake_run(16,[.1,.2])
        for field,value,pattern in [('physics',{'x':4},'physical'),('method',{'gauge':'changed'},'hardware'),
                                     ('wavelength',[1.5,1.6],'wavelength')]:
            b = self.fake_run(18,[.1,.2])
            b[field] = value
            with self.subTest(field=field), patch('backend.modal_mesh._run',side_effect=[a,b]), self.assertRaisesRegex(ValueError,pattern):
                compare_modal_meshes(['one','two'])

    def test_real_failed_and_passing_samples_count_separately(self):
        a = self.fake_run(16,[.5,.2])
        b = self.fake_run(20,[.6j,.2])
        v = _compare_pair(a,b)
        self.assertEqual(v['outcome'],'fail')
        self.assertEqual(v['phase']['fail'],1)
        self.assertEqual(v['power']['fail'],1)

