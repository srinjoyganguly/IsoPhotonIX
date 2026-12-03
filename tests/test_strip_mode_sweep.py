"""Regression tests for physically meaningful mode scans and registered mesh comparisons."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.parameter_sweep import StripMeshLimits, sweep_plan
from backend.strip_modes import strip_project
from backend.strip_sweep import mesh_report
from backend.sweep_replay import check_plan_identity
from isophotonix import sweeps


LIMITS = {'relative_neff': .005, 'relative_area': .01}
MESH = {'parameter': 'resolution', 'values': [48, 64, 96]}


def case(index, resolution, *, index_value=2., area=.3, qualified=True):
    return {'index': index, 'coordinates': [resolution], 'mode': {
        'family': 'quasi-TE', 'wavelength_um': 1.55, 'resolution': resolution,
        'n_eff': index_value, 'mode_area_um2': area, 'qualified': qualified}}


class StripSweepTests(unittest.TestCase):
    def setUp(self):
        self.source = strip_project().model_dump()
        self.study = self.source['studies'][0]['id']
        self.core = self.source['geometry']['objects'][0]['id']

    def plan(self, axes, **kwargs):
        return sweep_plan({'project': self.source, 'axes': axes, **kwargs}, self.study)

    def test_registration_binds_limits_and_preserves_original(self):
        original = copy.deepcopy(self.source)
        normal = self.plan([MESH])
        self.assertEqual(normal['sampling']['strip_mesh_limits'], LIMITS)
        tighter = {**LIMITS, 'relative_area': .005}
        other = self.plan([MESH], strip_mesh_limits=tighter)
        self.assertEqual(normal['cases'], other['cases'])
        self.assertNotEqual(normal['plan_sha256'], other['plan_sha256'])
        self.assertEqual(self.source, original)
        check_plan_identity(normal['plan_sha256'], self.study, normal['axes'], normal['sampling'], normal['cases'])
        with self.assertRaisesRegex(ValueError, 'registered plan'):
            check_plan_identity(normal['plan_sha256'], self.study, normal['axes'], other['sampling'], normal['cases'])
        sdk = sweeps.plan(self.source, self.study, [MESH], strip_mesh_limits=tighter)
        self.assertEqual(sdk['plan_sha256'], other['plan_sha256'])

    def test_cli_plans_same_fractional_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            project, axes, output = (folder / name for name in ('project.json','axes.json','preview.json'))
            project.write_text(json.dumps(self.source))
            axes.write_text(json.dumps([MESH]))
            parser = argparse.ArgumentParser()
            sweeps.add_cli(parser.add_subparsers())
            args = parser.parse_args(['sweep','plan',str(project),'--study',self.study,'--axes',str(axes),
                                      '--strip-relative-neff','.0025','--output',str(output)])
            sweeps.run_cli(args)
            preview = json.loads(output.read_bytes())
            self.assertEqual(preview['sampling']['strip_mesh_limits'], {**LIMITS,'relative_neff': .0025})

    def test_physical_axes_use_actual_cross_section_and_exclude_irrelevant_dimensions(self):
        axis = {'parameter':'size.y','objects':[self.core],'values':[.47,.535]}
        plan = self.plan([axis])
        self.assertEqual(plan['sampling'], {'kind':'cartesian'})
        self.assertEqual([c['estimate']['width_um'] for c in plan['cases']], [.47,.535])
        with self.assertRaisesRegex(ValueError, 'resolution-only'):
            self.plan([axis], strip_mesh_limits=LIMITS)
        for parameter in ('size.x','position.x','rotation_deg'):
            with self.subTest(parameter=parameter), self.assertRaisesRegex(ValueError, 'strip core width'):
                self.plan([{**axis,'parameter':parameter}])
        for parameter in ('cladding_index','wavelength_um'):
            spec = self.plan([{'parameter':parameter,'values':[1.4,1.5]}])
            self.assertEqual([c['estimate'][parameter] for c in spec['cases']], [1.4,1.5])
        for invalid in (0, True, float('nan'), float('inf'), .21):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                StripMeshLimits.model_validate({**LIMITS,'relative_area':invalid})

    def test_signed_changes_sorted_by_resolution_require_two_qualified_intervals(self):
        rows = [case(0,96), case(1,48,index_value=2.008,area=.302), case(2,64)]
        report = mesh_report(rows, LIMITS, True)
        self.assertEqual(report['status'], 'within limits on sampled meshes')
        self.assertEqual([p['coarse_case'] for p in report['pairs']], [1,2])
        self.assertAlmostEqual(report['pairs'][0]['signed_relative_neff'], .004)
        self.assertAlmostEqual(report['pairs'][0]['signed_relative_area'], .002/.3)
        self.assertEqual(mesh_report(rows[:2], LIMITS, True)['status'], 'needs two adjacent intervals')
        rows[2]['mode']['mode_area_um2'] = .34
        self.assertEqual(mesh_report(rows, LIMITS, True)['status'], 'exceeds limits')
        rows[2]['mode']['qualified'] = False
        inconclusive = mesh_report(rows, LIMITS, True)
        self.assertEqual(inconclusive['status'], 'inconclusive')
        self.assertTrue(all(p['signed_relative_area'] is None for p in inconclusive['pairs']))
        self.assertIsNone(mesh_report(rows, None, True))

    def test_partial_queue_keeps_missing_interior_resolution_as_a_gap(self):
        from backend.sweep_results import result
        project_plan = self.plan([MESH])
        config = self.source['studies'][0]['settings']
        axes = project_plan['axes']
        first = {**project_plan['cases'][0], 'axes':axes,'count':3,'sampling':project_plan['sampling'],
                 'plan_sha256':project_plan['plan_sha256']}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            class Manager:
                pass
            manager = Manager()
            manager.directory = directory
            data = []
            for index in (0,2):
                row = {**first,**project_plan['cases'][index]}
                job = {'id':str(index),'project':{},'config':config,'status':'queued'}
                folder = directory/str(index)
                folder.mkdir()
                (folder/'project.json').write_text('{}')
                data.append((job,row))
            with patch('backend.sweep_results.records',return_value=data),patch('backend.sweep_results.check_case_inputs'),patch('backend.sweep_results.digest',side_effect=[r['config_sha256'] for _,r in data]):
                report = result(manager, 'partial')
        self.assertFalse(report['fully_submitted'])
        self.assertEqual([(s['coarse_resolution'],s['fine_resolution']) for s in report['mesh_comparison']['pairs']], [(48,64),(64,96)])
        self.assertTrue(all(s['status']=='inconclusive' for s in report['mesh_comparison']['pairs']))
