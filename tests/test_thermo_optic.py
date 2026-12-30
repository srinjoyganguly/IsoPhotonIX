"""Exercise the public heat-example path without Meep or SciPy."""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from backend import thermo_optic as model
from isophotonix import materials
from scripts.thermo_si30 import Film

ROOT = Path(__file__).resolve().parents[1]


class ThermalWorkflow(unittest.TestCase):
    def test_matches_registered_solver_at_same_wavelength(self):
        # Measurement arrays are ordered by increasing wavelength. The
        # original independent script's argument is an increasing frequency bin.
        for i in range(9):
            project = materials.new_film_heat_project()
            project.studies[0].settings.heat_flow.wavelength_index = i
            answer = materials.thermo_optic(project, study='film-1')
            check = Film(bin_index=8-i).steady()
            self.assertEqual(answer['wavelength_um'], check['wavelength_um'])
            np.testing.assert_allclose(answer['centres']['mid_k'], check['heat_mid_temperature_k'],
                                       rtol=0, atol=1e-9)
            for key in ('r', 't'):
                self.assertLess(abs(complex(*answer['coupled'][key])-check[key]), 1e-11)

    def test_balance_signs_and_constant_limit(self):
        project = materials.new_film_heat_project()
        project.studies[0].settings.heat_flow.irradiance_w_m2 = 2.4e9
        a, b, c = [materials.thermo_optic(project, eta_per_k=x) for x in (-5e-4, 0., 5e-4)]
        self.assertLess(a['delta_A'], 0)
        self.assertGreater(c['delta_A'], 0)
        self.assertEqual(b['fixed'], b['coupled'])
        self.assertAlmostEqual(c['coupled']['peak_sampled_k'], 328.70650842, 7)
        for row in (a, b, c):
            y = row['coupled']
            self.assertAlmostEqual(y['R']+y['T']+y['A'], 1., 10)
            self.assertAlmostEqual(sum(y['outward_w_m2'])/y['absorbed_w_m2'], 1., 10)
            np.testing.assert_allclose(np.diff(row['faces']['flux_w_m2']),
                                       np.array(row['centres']['q_w_m3'])*.5e-6/96, rtol=1e-11)
            self.assertLessEqual(row['checks']['refinement_k'], .01)

    def test_invalid_case_or_project(self):
        project = materials.new_film_heat_project()
        for eta in (True, '0', float('nan'), float('inf'), -.001):
            with self.assertRaises(ValueError):
                materials.thermo_optic(project, eta_per_k=eta)
        for key, value in [('conductivity_w_m_k', 20.), ('irradiance_w_m2', 2.5e9),
                           ('front_temperature_k', 330.)]:
            edited = project.model_dump()
            edited['studies'][0]['settings']['heat_flow'][key] = value
            with self.assertRaises(ValueError):
                materials.thermo_optic(edited)
        for key, value in [('wavelength_index', True), ('wavelength_index', 9),
                           ('irradiance_w_m2', -1), ('other', 1)]:
            params = dict(wavelength_index=4, irradiance_w_m2=2e8, eta_per_k=.0005)
            params[key] = value
            with self.assertRaises(ValueError):
                model.calculate(params)
        changed = project.model_dump()
        changed['geometry']['materials'][0]['epsilon_inf'] += .01
        for bad in (changed, materials.new_causal_film_project()):
            with self.assertRaises(ValueError):
                materials.thermo_optic_bundle(bad)
        with self.assertRaises(ValueError):
            materials.thermo_optic(project, study='unrelated')

    def test_reject_failure(self):
        project = materials.new_film_heat_project()
        with patch.object(model, 'WEIGHTS', model.WEIGHTS * 1.2):
            with self.assertRaisesRegex(ValueError, 'flux'):
                materials.thermo_optic(project)
        with patch.object(model, '_index', return_value=np.zeros(96, complex)+1.8):
            with self.assertRaisesRegex(ValueError, 'absorption'):
                materials.thermo_optic_bundle(project)

    def test_cli_and_detached_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            cwd = Path(temp)
            def cli(*args, check=True):
                return subprocess.run([sys.executable, '-B', '-m', 'isophotonix', 'material', *args],
                                      env={**os.environ,'PYTHONPATH':str(ROOT/'src')}, cwd=cwd,
                                      check=check, capture_output=True, timeout=60)
            cli('heat-example', '-o', 'input.json')
            args = ('thermo-optic', 'input.json', '--eta-per-k', '-0.0005')
            cli(*args, '-o', 'out.json')
            expected = json.loads((cwd/'out.json').read_bytes())
            self.assertLess(expected['delta_A'], 0)
            cli(*args, '--bundle', 'model.zip')
            self.assertNotEqual(cli(*args, '-o', 'out.json', check=False).returncode, 0)
            self.assertEqual(json.loads((cwd/'out.json').read_bytes()), expected)
            with ZipFile(cwd/'model.zip') as archive:
                self.assertEqual(json.loads(archive.read('reference.json')), expected)
                self.assertEqual(archive.read('LICENSE'), (ROOT/'LICENSE').read_bytes())
                for name in ('faces', 'centres'):
                    rows = csv.DictReader(io.StringIO(archive.read(name+'.csv').decode()))
                    columns = {k:[] for k in rows.fieldnames}
                    for row in rows:
                        for k, v in row.items():
                            columns[k].append(float(v))
                    self.assertEqual(columns, expected[name])
                cells = json.loads(archive.read('replay.ipynb'))['cells']
                code, = [''.join(cell['source']) for cell in cells if cell['cell_type']=='code']
                for j, cmd in enumerate((['replay.py'], ['-c', code])):
                    folder = cwd/str(j)
                    archive.extractall(folder)
                    subprocess.run([sys.executable, '-E', '-B', *cmd], cwd=folder,
                                   check=True, capture_output=True, timeout=60)
                    self.assertEqual(json.loads((folder/'replayed.json').read_bytes()), expected)
