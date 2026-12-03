"""Time-domain material contract, open-project binding, measured ratios and local CLI."""
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient
from backend.app import app
from backend.causal_film import FilmStudy,example_film
from backend.geometry_draft import evaluate_material,validate_material
from backend.layout_study import LayoutStudy,example_layout
from backend.project import normalize_project
from backend.study3d import parse_study

ROOT=Path(__file__).resolve().parents[1]


class CausalFilmTests(unittest.TestCase):
    def test_known_resonance_positive_loss_and_multi_pole_superposition(self):
        model=example_film().geometry['materials'][0]
        model['valid_band_um']=[.8,2.]
        p=model['poles'][0]
        at_resonance=evaluate_material(model,1/p['resonance_per_um'])
        n=complex(at_resonance['n'],at_resonance['k'])
        self.assertAlmostEqual((n*n).real,model['epsilon_inf'])
        self.assertAlmostEqual((n*n).imag,p['delta_epsilon']*p['resonance_per_um']/p['gamma_per_um'])
        model['poles'].append(dict(delta_epsilon=.2,resonance_per_um=1.1,gamma_per_um=.04))
        for wavelength in (.9,1.2,1.6,2.):
            m=evaluate_material(model,wavelength);w=1/wavelength
            exact=model['epsilon_inf']+sum(p['delta_epsilon']/(1-(w/p['resonance_per_um'])**2-
                 1j*w*p['gamma_per_um']/p['resonance_per_um']**2) for p in model['poles'])
            self.assertAlmostEqual(complex(m['n'],m['k'])**2,exact)
            self.assertGreater(m['k'],0)
        with self.assertRaisesRegex(ValueError,'band'):evaluate_material(model,.79)

    def test_no_gain_zero_damping_nonfinite_or_undeclared_extrapolation(self):
        base=example_film().geometry['materials'][0]
        for field,value in (('gamma_per_um',0),('gamma_per_um',-1),('delta_epsilon',-.1),
                            ('resonance_per_um',float('nan')),('delta_epsilon',True)):
            m=copy.deepcopy(base);m['poles'][0][field]=value
            with self.assertRaises(ValueError):validate_material(m)
        for change in ({'poles':[]},{'epsilon_inf':.2},{'valid_band_um':[1.6,2.]},{'k':0.}):
            with self.assertRaises(ValueError):validate_material({**base,**change})

    def test_scene_binding_preserving_legacy_schemas_and_no_unsupported_3d(self):
        native=example_film().model_dump();project=normalize_project(native).model_dump()
        self.assertEqual(normalize_project(project).compile('film-1').model_dump(),native)
        self.assertEqual(parse_study(native).model_dump(),native)
        self.assertEqual(normalize_project(project).compile().layout()['cells'],native['resolution']*8)
        edited=copy.deepcopy(project);edited['geometry']['objects'][0]['size']['z']=.625
        self.assertEqual(normalize_project(edited).compile().geometry['objects'][0]['size']['z'],.625)
        edited['geometry']['objects'][0]['size']['x']=1.
        with self.assertRaisesRegex(ValueError,'full-XY'):normalize_project(edited).compile()
        bad=copy.deepcopy(project);bad['schema_version']=1
        with self.assertRaisesRegex(ValueError,'version 2'):normalize_project(bad)
        bad=copy.deepcopy(native);bad['geometry']['objects'].append({**bad['geometry']['objects'][0],'id':'hidden','visible':False})
        with self.assertRaisesRegex(ValueError,'One homogeneous'):FilmStudy.model_validate(bad)
        with self.assertRaises(ValueError):FilmStudy.model_validate({**native,'device':'gpu'})
        with self.assertRaisesRegex(ValueError,'constant, lossless'):
            LayoutStudy.model_validate({**example_layout().model_dump(),'geometry':native['geometry']})

    def test_band_grid_underresolution_and_causal_optical_import(self):
        n=example_film().model_dump()
        for vals in ({'wavelength_min_um':1.1},{'wavelength_max_um':1.425},{'frequency_points':2},{'pml_um':2.}):
            with self.assertRaises(ValueError):FilmStudy.model_validate({**n,**vals})
        m=copy.deepcopy(n);m['resolution']=16;m['geometry']['objects'][0]['size']['z']=.2
        with self.assertRaisesRegex(ValueError,'six cells'):FilmStudy.model_validate(m)

    def test_public_example_validate_compile_and_cli_no_clobber(self):
        c=TestClient(app);r=c.get('/api/materials/causal-film/example');self.assertEqual(r.status_code,200)
        p=r.json();self.assertEqual(c.post('/api/projects/validate',json=p).json(),p)
        self.assertEqual(c.post('/api/projects/film-1/config',json=p).json(),example_film().model_dump())
        with tempfile.TemporaryDirectory() as t:
            dest=Path(t)/'example.json'
            env={**os.environ,'PYTHONPATH':str(ROOT/'src')}
            cmd=[sys.executable,'-m','isophotonix','material','example','-o',str(dest)]
            subprocess.run(cmd,env=env,cwd=t,check=True,capture_output=True)
            self.assertEqual(json.loads(dest.read_bytes()),p)
            self.assertNotEqual(subprocess.run(cmd,env=env,cwd=t,capture_output=True).returncode,0)
