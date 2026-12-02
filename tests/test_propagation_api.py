"""Check the Studio transport against the offline computation."""
import unittest

from fastapi.testclient import TestClient

from backend.app import app
from backend.propagation import compare_propagation, propagation_csv
from backend.project import MAX_PROJECT_BYTES


class PropagationApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.url = '/api/analysis/propagation'
        mode = {'guide_id':'test-guide', 'mode_id':'TE0', 'wavelength_um':1.55, 'qualified':True}
        pair = {'id':'guide', 'propagation_length_um':3, 'phase_tolerance_rad':.1,
                'case':dict(mode, name='observed', n_eff=2.01), 'reference':dict(mode, name='reference', n_eff=2)}
        self.data = {'schema':'isophotonix-propagation-comparison', 'schema_version':1, 'comparisons':[pair]}

    def test_identical_results_and_export_content(self):
        report = compare_propagation(self.data)
        self.assertEqual(self.client.post(self.url,json=self.data).json(),report)
        response = self.client.post(self.url+'?format=csv',json=self.data)
        self.assertEqual(response.text,propagation_csv(report))
        self.assertIn('attachment',response.headers['content-disposition'])

    def test_upload_limits_and_matching_requirements(self):
        self.data['comparisons'][0]['reference']['mode_id']='other-mode'
        self.assertEqual(self.client.post(self.url,json=self.data).status_code,422)
        headers={'content-type':'application/json'}
        self.assertEqual(self.client.post(self.url,content=b'x'*(MAX_PROJECT_BYTES+1),headers=headers).status_code,413)
        self.assertEqual(self.client.post(self.url,content=b'{"comparisons":[],"comparisons":[]} ',headers=headers).status_code,422)
        self.assertEqual(self.client.post(self.url,content=b'text').status_code,415)

