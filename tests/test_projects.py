"""Project files, immutable layout snapshots and migration at public entry points."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.app import app
from backend.jobs import JobManager
from backend.layout_study import example_layout
from backend.project import MAX_PROJECT_BYTES, new_project, normalize_project, read_project


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.input = example_layout().model_dump()
        self.project = normalize_project(self.input)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_legacy_layout_replays_and_imports_have_stable_ids(self):
        doc = self.project
        self.assertEqual(doc.compile().model_dump(), self.input)
        reopened = normalize_project(json.loads(json.dumps(self.input, sort_keys=True)))
        self.assertEqual(doc, reopened)
        previous = copy.deepcopy(self.input['geometry'])
        previous['schema'] = 'photonics-workbench-geometry'
        self.assertEqual(normalize_project(previous).geometry, previous)
        self.assertEqual(normalize_project(previous).studies, [])

    def test_sdk_round_trip_create_only_and_atomic_replace(self):
        from src.isophotonix.project import save_project
        target = self.root / 'layout.isophotonix.json'
        save_project(self.project, target)
        self.assertEqual(self.project, read_project(target))
        first = target.read_bytes()
        other = new_project('A second layout')
        with self.assertRaises(FileExistsError):
            save_project(other, target)
        self.assertEqual(target.read_bytes(), first)
        save_project(other, target, overwrite=True)
        self.assertEqual(read_project(target).id, other.id)
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_source_cli_and_sdk_work_outside_checkout(self):
        env = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1]/'src')}
        def invoke(*args):
            return subprocess.run([sys.executable, '-m', 'isophotonix', *args], env=env, cwd=self.root,
                                  text=True, capture_output=True, check=True).stdout
        name = 'transport.isophotonix.json'
        invoke('project', 'new', '--name', 'Transport', '-o', name)
        self.assertEqual(json.loads(invoke('project', 'validate', name))['name'], 'Transport')
        result = subprocess.run([sys.executable, '-c',
            'from isophotonix.project import read_project; print(read_project("transport.isophotonix.json").name)'],
            env=env, cwd=self.root, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), 'Transport')

    def test_bounded_body_schema_ids_and_unknown_fields(self):
        path = '/api/projects/validate'
        value = self.project.model_dump()
        for delta in ({'schema_version': True}, {'schema_version': 1.0}, {'schema_version': 9},
                      {'id': '../x'}, {'studies': value['studies'] * 2}, {'geometry_file': 'untrusted.py'}):
            with self.subTest(delta=delta):
                self.assertEqual(self.client.post(path, json={**value, **delta}).status_code, 422)
        nested = copy.deepcopy(value)
        nested['studies'][0]['settings']['geometry'] = value['geometry']
        self.assertEqual(self.client.post(path, json=nested).status_code, 422)
        for raw in ('{"a":1,"a":2}', '{"n":NaN}', '[' * 1050 + ']' * 1050):
            response = self.client.post(path, content=raw, headers={'Content-Type':'application/json'})
            self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.post(path, content=b'x'* (MAX_PROJECT_BYTES+1),
                                          headers={'Content-Type':'application/json'}).status_code, 413)
        self.assertEqual(self.client.post(path, content=b'{}').status_code, 415)

    def test_empty_new_and_physical_edits_bind_only_on_compile(self):
        new = self.client.post('/api/projects/new', json={'name': ' Vertical coupler '})
        self.assertEqual(new.status_code, 200, new.text)
        self.assertEqual(new.json()['name'], 'Vertical coupler')
        self.assertEqual(new.json()['geometry']['objects'], [])
        value = self.project.model_dump()
        prior = self.project.compile().model_dump()
        value['geometry']['domain']['x'] += 1
        changed = self.client.post('/api/projects/field-1/config', json=value)
        self.assertEqual(changed.status_code, 200, changed.text)
        self.assertNotEqual(changed.json()['geometry'], prior['geometry'])
        self.assertEqual(changed.json()['geometry'], value['geometry'])
        empty = {**value, 'geometry': new.json()['geometry']}
        self.assertEqual(self.client.post('/api/projects/validate', json=empty).status_code, 200)
        self.assertEqual(self.client.post('/api/projects/field-1/config', json=empty).status_code, 422)
        self.assertEqual(self.client.post('/api/projects/unknown/config', json=value).status_code, 422)

    def test_submission_binds_project_and_study_in_result_store(self):
        manager = JobManager(self.root)
        value = self.project.model_dump()
        capabilities = {'targets': [{'solver':'meep','device':'cpu','available':True}]}
        with patch('backend.app.manager', manager), patch('backend.app.capabilities', return_value=capabilities), \
                patch.object(manager, '_schedule'):
            result = self.client.post('/api/projects/field-1/jobs', json=value)
        self.assertEqual(result.status_code, 202, result.text)
        job = result.json()
        folder = self.root / job['id']
        payload = (folder/'project.json').read_bytes()
        self.assertEqual(json.loads(payload), value)
        self.assertEqual(hashlib.sha256(payload).hexdigest(), job['project']['sha256'])
        self.assertEqual(job['project']['study_id'], 'field-1')
        self.assertEqual(job['config'], self.input)
        self.assertEqual(json.loads((folder/'config.json').read_bytes()), self.input)

    def test_standalone_exports_carry_both_editable_project_and_frozen_config(self):
        value = self.project.model_dump()
        reply = self.client.post('/api/projects/field-1/export', json=value)
        self.assertEqual(reply.status_code, 200, reply.text[:300] if reply.status_code != 200 else '')
        with zipfile.ZipFile(io.BytesIO(reply.content)) as bundle:
            names = set(bundle.namelist())
            self.assertTrue({'study.py', 'study.ipynb', 'config.json', 'project.json', 'project-origin.json'} <= names)
            project = bundle.read('project.json')
            origin = json.loads(bundle.read('project-origin.json'))
            self.assertEqual(json.loads(bundle.read('config.json')), self.input)
            self.assertEqual(json.loads(project), value)
            self.assertEqual(hashlib.sha256(project).hexdigest(), origin['sha256'])
            self.assertEqual(origin['study_id'], 'field-1')

    def test_project_results_are_scoped_paged_and_sorted_by_time(self):
        manager = JobManager(self.root)
        origin = {'id': self.project.id}
        for i in range(40, -1, -1):
            job_id = f'job-{i}'
            manager.jobs[job_id] = dict(id=job_id, created_at=f'2026-12-02T01:{i:02}:00Z', status='completed',
                                        project=origin if i < 5 else {'id':'another'}, config=self.input)
        with patch('backend.app.manager', manager):
            url = f'/api/projects/{self.project.id}/jobs'
            rows = self.client.get(url, params={'limit': 2,'offset': 1}).json()
            self.assertEqual([row['id'] for row in rows], ['job-3','job-2'])
            self.assertNotIn('geometry', rows[0]['config'])
            self.assertEqual(self.client.get(url, params={'limit': 101}).status_code, 422)
            self.assertEqual(self.client.get('/api/projects/missing/jobs').json(), [])

    def test_saved_project_export_and_tampering(self):
        # A small internally consistent fixture checks the archive contract only.
        from backend.project import snapshot
        config = self.project.compile().model_dump()
        manager = JobManager(self.root)
        with patch.object(manager, '_schedule'):
            job = manager.submit(config, project_snapshot=snapshot(self.project, 'field-1'))
        manager.jobs[job['id']]['status'] = 'completed'
        output = self.root / job['id']
        meta = {'config': config, 'solver': 'meep', 'actual_device': 'CPU', 'geometry_translation': {}}
        (output/'metadata.json').write_text(json.dumps(meta))
        ey = np.ones((2, 2, 2))
        axis = np.arange(2.)
        np.savez(output/'arrays.npz', field=ey, fields=np.stack([ey, ey, ey]), epsilon=ey,
                 x_um=axis, y_um=axis, z_um=axis)
        url = f"/api/jobs/{job['id']}"
        with patch('backend.app.manager', manager):
            passport = self.client.get(url+'/passport')
            self.assertEqual(passport.status_code, 200, passport.text)
            self.assertEqual(passport.json()['project'], job['project'])
            archive = self.client.get(url+'/export')
            self.assertEqual(archive.status_code, 200)
            with zipfile.ZipFile(io.BytesIO(archive.content)) as zipped:
                self.assertEqual(zipped.read('project.json'), (output/'project.json').read_bytes())
                self.assertEqual(json.loads(zipped.read('manifest.json'))['project'], job['project'])
                self.assertIn(b'field-1', zipped.read('passport.html'))
            manager.jobs[job['id']]['project']['study_id'] = 'different'
            for endpoint in ('passport', 'export', 'reproduce'):
                self.assertEqual(self.client.get(url+'/'+endpoint).status_code, 409)
            manager.jobs[job['id']]['project']['study_id'] = 'field-1'
            (output/'project.json').write_bytes(b'{}')
            self.assertEqual(self.client.get(url+'/passport').status_code, 409)

    def test_multiple_study_selection_and_target_refusal(self):
        value = self.project.model_dump()
        second = copy.deepcopy(value['studies'][0])
        second.update(id='nvidia', name='NVIDIA execution')
        second['settings'].update(solver='fdtdx', device='gpu')
        value['studies'].append(second)
        doc = normalize_project(value)
        with self.assertRaisesRegex(ValueError, 'Select a study ID'):
            doc.compile()
        self.assertEqual(doc.compile('nvidia').device, 'gpu')
        capabilities = {'targets': [{'solver':'fdtdx','device':'gpu','available':False, 'reason':'GPU unavailable'}]}
        with patch('backend.app.capabilities', return_value=capabilities), patch('backend.app.manager.submit') as submit:
            result = self.client.post('/api/projects/nvidia/jobs', json=value)
        self.assertEqual(result.status_code, 409)
        submit.assert_not_called()
