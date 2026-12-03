"""Editable unit cell reproduces an independently time-domain-checked diffraction spectrum."""
import json
from pathlib import Path
import unittest

import numpy as np

from backend.periodic import solve_periodic
from backend.periodic_project import published_tooth_project


class ToothProject(unittest.TestCase):
    def test_native_geometry_and_wavelengths(self):
        project = published_tooth_project()
        spec = project.compile()
        self.assertEqual(spec.device, 'cpu')
        self.assertEqual(published_tooth_project('gpu').compile().device, 'gpu')
        self.assertEqual(spec.study_type, 'periodic-te')
        self.assertEqual(spec.wavelength_um[spec.field_wavelength_index], 1.55)
        self.assertEqual(len(project.geometry['objects']), 4)
        np.testing.assert_allclose([s.thickness_um for s in spec.layers], [.42, .16, .1, 2.], atol=1e-14)
        self.assertAlmostEqual(spec.layers[1].fill, .8, places=13)
        proof = Path(__file__).resolve().parents[1] / 'docs/verification/finite-fiber-periodic-tooth.json'
        registered = json.loads(proof.read_bytes())
        self.assertTrue(registered['all_registered_native_gates_passed'])
        result = solve_periodic(spec.model_dump())
        actual = [[s['R'], s['T']] for s in result['samples']]
        np.testing.assert_allclose(actual, registered['continuous']['17']['R_T'], rtol=0, atol=1e-8)
        np.testing.assert_allclose(actual, registered['continuous']['25']['R_T'], rtol=0, atol=.00016)
        field = result['samples'][20]['field_profile']
        self.assertEqual((len(field['x_um']), len(field['depth_um'])), (138,595))
        for case in registered['native_comparison']:
            at = spec.wavelength_um.index(case['wavelength_nm']/1000)
            np.testing.assert_allclose(actual[at], case['native'][-1]['power'], rtol=0, atol=.015)

    def test_edit_changes_cell_scattering(self):
        project = published_tooth_project()
        patterned = next(s for s in project.geometry['objects'] if s['id'] == 'layer-2')
        patterned['size']['x'] = .62
        spec = project.compile()
        self.assertEqual(spec.layers[1].fill, 1.)
        cfg = dict(spec.model_dump(), wavelength_um=[1.55], field_wavelength_index=0)
        self.assertLess(solve_periodic(cfg)['samples'][0]['R'], .95)
