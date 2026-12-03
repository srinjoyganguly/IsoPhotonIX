"""CLI, SDK, saved projects, and the Studio API share one solver-free geometry check."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend.app import app
from isophotonix.cli import main
from isophotonix.diffraction import example_periodic_project, fdfd_project
from isophotonix.project import recommend_studies, save_project


class PublicProjectRecommendation(unittest.TestCase):
    def test_saved_fdfd_same_result_through_api_file_and_sdk(self):
        src = example_periodic_project()
        design = fdfd_project(src,src.studies[0].id,64,target='fdfd/cpu')
        with TemporaryDirectory() as tmp, patch('backend.capabilities._probe',side_effect=AssertionError('unexpected probe')):
            path=save_project(design,Path(tmp)/'project.json')
            expected=recommend_studies(design,'diffraction')
            response=TestClient(app).post('/api/projects/recommend?quantity=diffraction',json=design.model_dump())
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.json(),expected)
            with redirect_stdout(StringIO()) as captured:
                self.assertEqual(main(['project','recommend',str(path),'--quantity','diffraction']),0)
            self.assertEqual(json.loads(captured.getvalue()),expected)
        result=next(r for r in expected['routes'] if r['study_type']=='periodic-fdfd')
        self.assertEqual(result['status'],'saved-admitted')
        self.assertEqual(result['study_id'],design.studies[-1].id)
        self.assertEqual(result['target'],{'solver':'fdfd','device':'cpu'})
        self.assertTrue(any('× 64' in fact for fact in result['facts']))
        self.assertFalse(expected['solver_started'])
        self.assertEqual(recommend_studies(design.model_dump(),'diffraction'),expected)
        with self.assertRaisesRegex(ValueError,'supported physical quantity'):
            recommend_studies(design,'unknown')
