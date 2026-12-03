import copy
import tempfile
from pathlib import Path
import json
import os
import subprocess
import sys
import unittest

import numpy as np
from fastapi.testclient import TestClient
from backend.app import app
from backend.causal_film import example_film,example_film_heat,FilmStudy
from backend.film_heat import steady_conduction,derive,validate_heat_arrays

ROOT=Path(__file__).resolve().parents[1]


class FilmHeat(unittest.TestCase):
    def test_constant_generation_exact_solution_and_outward_flux(self):
        for count in (1,2,37):
            q=np.full(count,2e14);d=.5e-6;conductivity=1.4;front=310.;rear=300.
            result=steady_conduction(d,q,conductivity,front,rear)
            for x,key in ((np.linspace(0,d,count+1),'heat_face_temperature_k'),
                          ((np.arange(count)+.5)*d/count,'heat_mid_temperature_k')):
                exact=front+(rear-front)*x/d+q[0]*x*(d-x)/(2*conductivity)
                np.testing.assert_allclose(result[key],exact,rtol=0.,atol=2e-12)
            flux=result['heat_flux_plus_z_w_m2']
            self.assertAlmostEqual((flux[-1]-flux[0])/(q[0]*d),1.)
        np.testing.assert_allclose(steady_conduction(d,np.zeros(3),conductivity,front,rear)['heat_face_temperature_k'],
                                   np.linspace(front,rear,4))

    def test_no_temperature_when_optical_field_or_independent_power_is_unqualified(self):
        cfg=example_film_heat().model_dump();index=cfg['heat_flow']['wavelength_index'];w=np.full(9,1.55)
        z=np.linspace(-.3,.3,101);field=np.ones(101,dtype=complex)
        raw={'wavelength_um':w,'reference_dft_final':np.ones((2,9),complex),'heat_dft_z_um':z,
            'heat_dft_final':field,'heat_dft_mid':field,'valid_bin':np.ones(9,bool),'flux_R':np.zeros(9),'flux_T':np.zeros(9)}
        base,report=derive(cfg,raw)
        raw['flux_T'][index]=1-report['integrated_absorptance']
        base,report=derive(cfg,raw);self.assertTrue(report['qualified'])
        for change in [{'valid_bin':np.zeros(9,bool)},{'heat_dft_mid':field*0.9},{'flux_T':np.ones(9)}]:
            arrays,rec=derive(cfg,{**raw,**change});self.assertFalse(rec['qualified'])
            self.assertNotIn('heat_face_temperature_k',arrays)
        corrupt={**raw,**base,'heat_mid_temperature_k':base['heat_mid_temperature_k']+.02}
        with self.assertRaisesRegex(ValueError,'differs'):validate_heat_arrays(cfg,corrupt)
        with self.assertRaisesRegex(ValueError,'cover'):
            derive(cfg,{**raw,'heat_dft_z_um':z*.01})

    def test_optional_schema_and_physical_settings_validation(self):
        native=example_film().model_dump();self.assertNotIn('heat_flow',native)
        cfg=example_film_heat().model_dump();settings=cfg['heat_flow']
        for updates in ({'wavelength_index':9},{'irradiance_w_m2':0},{'conductivity_w_m_k':0},
                        {'rear_temperature_k':-1},{'front_temperature_k':float('nan')}):
            with self.assertRaises(ValueError):FilmStudy.model_validate({**cfg,'heat_flow':{**settings,**updates}})
        self.assertEqual(FilmStudy.model_validate(native).model_dump(),native)

    def test_normal_example_paths_match_portable_gui_project(self):
        c=TestClient(app);res=c.get('/api/materials/film-heat/example');res.raise_for_status()
        doc=res.json()
        self.assertEqual(c.post('/api/projects/film-1/config',json=doc).json(),example_film_heat().model_dump())
        with tempfile.TemporaryDirectory() as temp:
            dest=Path(temp)/'heat.json'
            cmd=[sys.executable,'-m','isophotonix','material','heat-example','-o',str(dest)]
            subprocess.run(cmd,cwd=temp,env={**os.environ,'PYTHONPATH':str(ROOT/'src')},check=True,capture_output=True)
            self.assertEqual(json.loads(dest.read_bytes()),doc)
