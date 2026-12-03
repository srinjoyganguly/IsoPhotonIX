"""Portable project binding and reverse translation for finite-height modal studies."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from fastapi.testclient import TestClient

from backend.app import app
from backend.jobs import JobManager
from backend.ports3d import example_ports3d
from backend.project import normalize_project
from backend.study3d import example3d


class ProjectPortTests(unittest.TestCase):
    def test_both_historical_scene_names_round_trip_including_substrate(self):
        for schema in ('isophotonix-geometry', 'photonics-workbench-geometry'):
            for kind in ('gap','straight'):
                with self.subTest(schema=schema, kind=kind):
                    legacy = example_ports3d(kind).model_dump()
                    legacy['geometry'] = example3d().geometry.model_dump()
                    legacy['geometry']['schema'] = schema
                    original = copy.deepcopy(legacy)
                    project = normalize_project(legacy)
                    self.assertEqual(project.schema_version, 2)
                    self.assertEqual(legacy, original)
                    self.assertEqual(project.compile().model_dump(), original)
                    self.assertEqual(normalize_project(project.model_dump()), project)
                    self.assertEqual(normalize_project(legacy).id, project.id)
                    self.assertEqual(project.studies[0].settings.substrate_object_id, 'substrate')
                    self.assertEqual(len(project.geometry['objects']), 3 if kind=='gap' else 2)

    def test_gap_is_reconstructed_from_scene_and_modes_publish_physical_planes(self):
        project = normalize_project(example_ports3d('gap').model_dump()).model_dump()
        original = copy.deepcopy(project)
        left, right = project['geometry']['objects']
        gap = .5
        for obj, sign in ((left,-1), (right,1)):
            obj['position']['x'] = sign*(8+gap)/4
            obj['size'].update(x=(8-gap)/2, y=.875)
            obj['visible'] = False
        compiled = normalize_project(project).compile()
        self.assertEqual(compiled.gap_um, gap)
        self.assertEqual(compiled.core.size.y, .875)
        self.assertFalse(compiled.core.visible)
        self.assertEqual(compiled.layout()['port_1_x_um'], -1.75)
        self.assertEqual(compiled.layout()['port_2_x_um'], 1.75)
        self.assertEqual(normalize_project(original).compile().gap_um, .25)
        changed = copy.deepcopy(project)
        changed['studies'][0]['settings']['gap_um'] = .125
        with self.assertRaises(ValueError):
            normalize_project(changed)

    def test_no_loss_of_hidden_wrong_shape_unbound_or_unmatched_geometry(self):
        original = normalize_project(example_ports3d('gap').model_dump()).model_dump()
        def reject(change):
            value = copy.deepcopy(original)
            change(value['geometry']['objects'],value['studies'][0]['settings'])
            with self.assertRaises(ValueError):
                normalize_project(value).compile()
        reject(lambda o,s:o.append({**o[0], 'id':'hidden', 'visible':False}))
        reject(lambda o,s:s.update(core_object_ids=['core-right','core']))
        reject(lambda o,s:s.update(core_object_ids=['core','core']))
        reject(lambda o,s:s.update(substrate_object_id='core'))
        reject(lambda o,s:o[1].update(refractive_index=2.1))
        reject(lambda o,s:o[1]['size'].update(z=.6))
        reject(lambda o,s:o[1]['position'].update(x=1.8))
        reject(lambda o,s:o[0].update(rotation_deg=90))
        reject(lambda o,s:o[0].update(kind='cylinder'))
        reject(lambda o,s:s.update(solver='meep',device='gpu'))

    def test_v2_scalar_materials_and_stable_user_object_ids(self):
        value = normalize_project(example_ports3d('straight').model_dump()).model_dump()
        scene = value['geometry']
        scene['objects'][0].update(id='selected-core',material_id='test-material')
        value['studies'][0]['settings']['core_object_ids'] = ['selected-core']
        material = dict(id='test-material',name='Known constant',model='constant-nk',
                        reference_wavelength_um=1.55,source='',notes='',n=2.,k=0.)
        scene.update(schema_version=2, materials=[material], components=[])
        self.assertEqual(normalize_project(value).compile().core.refractive_index, 2.)
        self.assertEqual(value['geometry']['objects'][0]['id'], 'selected-core')
        material['k'] = .001
        with self.assertRaisesRegex(ValueError,'lossless'):
            normalize_project(value).compile()
        material.update(model='tabulated-nk',n=[2.,2.],k=[0.,0.],wavelength_um=[1.4,1.7])
        with self.assertRaisesRegex(ValueError,'constant'):
            normalize_project(value).compile()

    def test_multi_study_and_explicit_project_version_target(self):
        project = normalize_project(example_ports3d('gap').model_dump()).model_dump()
        bad = copy.deepcopy(project)
        bad['schema_version'] = 1
        with self.assertRaisesRegex(ValueError,'version 2'):
            normalize_project(bad)
        for key in ('device','solver'):
            bad = copy.deepcopy(project)
            del bad['studies'][0]['settings'][key]
            with self.assertRaises(ValueError):
                normalize_project(bad)
        second = copy.deepcopy(project['studies'][0])
        second.update(id='ports-gpu',name='Same gap on CUDA')
        second['settings'].update(solver='fdtdx', device='gpu')
        project['studies'].append(second)
        doc=normalize_project(project)
        with self.assertRaisesRegex(ValueError, 'Select a study'):
            doc.compile()
        self.assertEqual(doc.compile('ports-gpu').device,'gpu')
        self.assertEqual(doc.compile('ports-1').core,doc.compile('ports-gpu').core)

    def test_modal_admission_checks_one_requested_target_without_enumerating_others(self):
        from backend import ports_capabilities as runtime
        record = {'solver':'meep','device':'cpu','available':True}
        with patch.object(runtime,'_cache',None), patch.object(runtime,'_probe',return_value=record) as probe:
            self.assertEqual(runtime.port_capabilities(target=('meep','cpu')),{'targets':[record]})
            probe.assert_called_once_with(('meep','cpu'))

    def test_project_modal_probe_admission_snapshot_and_dual_export(self):
        project = normalize_project(example_ports3d('gap').model_dump())
        value = project.model_dump()
        tools = TestClient(app)
        with tempfile.TemporaryDirectory() as directory:
            manager = JobManager(Path(directory))
            with patch('backend.app.manager',manager), patch.object(manager,'_schedule'), \
                 patch('backend.app.capabilities',side_effect=AssertionError('Expected the modal-specific probe.')), \
                 patch('backend.app.port_capabilities') as modal:
                modal.return_value = {'targets':[{'solver':'meep','device':'cpu','available':False,'reason':'MPB unavailable'}]}
                url='/api/projects/ports-1'
                response = tools.post(url+'/jobs',json=value)
                modal.assert_called_once_with(target=("meep", "cpu"))
                self.assertEqual(response.status_code,409)
                self.assertIn('MPB unavailable',response.text)
                modal.return_value['targets'][0]['available'] = True
                job = tools.post(url+'/jobs',json=value)
                self.assertEqual(job.status_code,202,job.text)
                saved = Path(directory)/job.json()['id']
                self.assertEqual(json.loads((saved/'config.json').read_bytes()),project.compile().model_dump())
                origin = job.json()['project']
                self.assertEqual(origin['sha256'],hashlib.sha256((saved/'project.json').read_bytes()).hexdigest())
                bundle = tools.post(url+'/export',json=value)
                self.assertEqual(bundle.status_code,200)
                with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
                    self.assertEqual(json.loads(archive.read('config.json')),project.compile().model_dump())
                    self.assertEqual(json.loads(archive.read('project.json')),value)
                    self.assertIn('study.py',archive.namelist())
                    self.assertIn('study.ipynb',archive.namelist())
