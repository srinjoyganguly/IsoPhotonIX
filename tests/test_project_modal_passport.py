"""A project passport must bind the compiled study, geometry and selected project."""
import tempfile
import unittest
from pathlib import Path

from backend.layout_study import example_layout
from backend.passport import _project_file
from backend.ports3d import example_ports3d
from backend.project import normalize_project, snapshot


class ProjectPassportTests(unittest.TestCase):
    def test_compiled_modal_and_field_studies_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for example in (example_layout(), example_ports3d('gap'), example_ports3d('straight')):
                with self.subTest(study=example.study_type):
                    config = example.model_dump()
                    project = normalize_project(config)
                    payload, identity = snapshot(project, project.studies[0].id)
                    (root / 'project.json').write_bytes(payload)
                    self.assertEqual(_project_file(root, identity, config)['sha256'], identity['sha256'])

    def test_changed_gap_project_digest_and_selected_study_are_rejected(self):
        config = example_ports3d('gap').model_dump()
        project = normalize_project(config)
        payload, identity = snapshot(project, project.studies[0].id)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'project.json'
            path.write_bytes(payload)
            with self.assertRaisesRegex(ValueError, 'executed physical configuration'):
                _project_file(root, identity, {**config, 'gap_um': config['gap_um'] + .125})
            with self.assertRaisesRegex(ValueError, 'study selection'):
                _project_file(root, {**identity, 'study_id': 'absent'}, config)
            path.write_bytes(payload + b'\n')
            with self.assertRaisesRegex(ValueError, 'project at submission'):
                _project_file(root, identity, config)
