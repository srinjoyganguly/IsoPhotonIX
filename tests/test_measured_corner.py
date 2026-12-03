import math
import unittest

from fastapi.testclient import TestClient
from backend.app import app
from backend.etch_profile import build_profile, measured_die_corner
from backend.project import normalize_project
from isophotonix.fabrication import fabricate_profile


class DieMeanTests(unittest.TestCase):
    def test_paired_means_and_independent_trapezoid(self):
        for die,bottom,h in [('center',469.34,211.58),('edge',463.88,212.86)]:
            recipe,record=measured_die_corner(die)
            result=build_profile(recipe)
            rail=result['report']['rails'][0]
            top=bottom-2*h/math.tan(math.radians(85))
            self.assertAlmostEqual(rail['base_width_um'],bottom/1000,places=12)
            self.assertAlmostEqual(rail['top_width_um'],top/1000,places=12)
            self.assertAlmostEqual(result['report']['retained_cross_section_um2'],(top+bottom)*h/2e6,places=12)
            self.assertEqual(record['optically_extracted_mean_height_nm'],h)
            built=fabricate_profile(recipe,target='meep/cpu',resolution=32)
            self.assertEqual(normalize_project(built['project']).compile().device,'cpu')
            response=TestClient(app).get('/api/fabrication/etch-profile/measured/'+die)
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.json()['recipe'],recipe)
        with self.assertRaises(ValueError):measured_die_corner('unknown')
