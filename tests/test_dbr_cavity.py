import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from fastapi.testclient import TestClient
from backend.app import app
from backend.dbr_cavity import design,compile_scene,outgoing_pole,pole_denominator
from backend.dbr_study import example_dbr,example_active_dbr,DbrStudy
from backend.cavity_loss import measure_window
from backend.project import normalize_project
from backend.laser_rates import scales,steady,dimensionless_rhs

ROOT=Path(__file__).resolve().parents[1]

class PassiveDbr(unittest.TestCase):
    def test_scene_matches_every_physical_layer_and_mirror_order(self):
        for left in (2,3):
            for right in (2,3):
                cfg=example_dbr(left,right).model_dump()
                self.assertEqual(compile_scene(cfg),design(left,right,256,.04))
                p=normalize_project(cfg);self.assertEqual(p.compile('cavity-1').model_dump(),cfg)
                cfg['geometry']['objects'].reverse()
                # Physical order depends on coordinates, not editor-list order.
                self.assertEqual(compile_scene(cfg),design(left,right,256,.04))

    def test_reject_horizontal_offset_wrong_index_additional_object_and_partial_pair(self):
        for edit in ('index','x','unknown','pair','transverse','target'):
            n=example_dbr().model_dump();o=n['geometry']['objects'][0]
            if edit=='index':o['refractive_index']+=.1
            if edit=='x':o['size']['x']=1.;o['position']['x']=.1
            if edit=='unknown':n['geometry']['objects'].append({**o,'id':'box'})
            if edit=='pair':n['geometry']['objects'].pop()
            if edit=='transverse':o['size']['y']=.8
            if edit=='target':n['device']='gpu'
            with self.assertRaises(ValueError):DbrStudy.model_validate(n)

    def test_stable_physical_pole_and_reversal(self):
        for left,right in [(2,2),(2,3),(3,3)]:
            cfg=design(left,right,256,.04);pole=outgoing_pole(cfg)
            self.assertLess(pole['imag_frequency_per_um'],0)
            self.assertLess(abs(pole_denominator(complex(pole['frequency_per_um'],pole['imag_frequency_per_um']),cfg)),1e-8)
            self.assertAlmostEqual(pole['q'],outgoing_pole(design(right,left,256,.04))['q'],places=7)
            self.assertLess(pole['q'],outgoing_pole(design(left,right,256,0.))['q'])

    def test_extract_known_signed_source_free_decay_and_power(self):
        t=np.arange(0,100,.125);omega=4.;alpha=.018;u=2.*np.exp(-2*alpha*t);power=2*alpha*u
        a=dict(time_after_source_um_c=t,probe_ex=np.cos(omega*t+.2)*np.exp(-alpha*t),
               energy=u,escape_front=.3*power,escape_rear=.5*power,absorbed_core=.2*power)
        r=measure_window(a,25,75);self.assertAlmostEqual(r['q'],omega/(2*alpha),places=8)
        self.assertLess(r['boundary_balance_relative'],1e-5)
        self.assertAlmostEqual(r['energy_loss_fractions']['absorption'],.2)
        with self.assertRaisesRegex(ValueError,'negative dissipation'):
            measure_window({**a,'absorbed_core':-power},25,75)
        with self.assertRaises(ValueError):measure_window({**a,'probe_ex':np.zeros_like(t)},25,75)

    def test_api_cli_portable_project_match_and_no_overwrite(self):
        c=TestClient(app)
        with tempfile.TemporaryDirectory() as t:
            for active in (False,True):
                doc=c.get('/api/cavities/dbr/'+('active-example' if active else 'example')).json()
                target=Path(t)/('active.json' if active else 'passive.json')
                cmd=[sys.executable,'-m','isophotonix','cavity','example',*(['--active'] if active else []),'-o',str(target)]
                env={**os.environ,'PYTHONPATH':str(ROOT/'src')}
                subprocess.run(cmd,cwd=t,env=env,check=True,capture_output=True)
                self.assertEqual(json.loads(target.read_bytes()),doc)
                self.assertNotEqual(subprocess.run(cmd,cwd=t,env=env,capture_output=True).returncode,0)
                self.assertEqual(c.post('/api/projects/cavity-1/config',json=doc).json()['study_type'],'dbr-cavity-1d')


class ActiveSheet(unittest.TestCase):
    def test_physical_scales_and_dark_limiting_cases(self):
        s=example_active_dbr().model_dump()['active_model']
        w={'partial_kappa_per_um_c':{'left':.01,'right':.03,'absorption':.04},'kappa_energy_per_um_c':.081,'frequency_per_um':.66}
        p=scales({'qualified':True,'windows':[w,w,w]},s);J=p['threshold_current_density_a_m2']
        np.testing.assert_allclose(steady(np.array([0,.5*J,J,2*J]),s,p,beta=0),[[0,.5,1,1],[0,0,0,1]])
        for multiple in (0,.1,1,3,100):
            x,y=steady(np.array([multiple*J]),s,p)
            dx,dy=dimensionless_rhs(multiple*J,s,p)[0](0,(x[0],y[0]))
            self.assertLess(abs(dx),1e-9);self.assertLess(abs(dy)/(p['total_rate_s']*p['carrier_lifetime_s']),1e-9)
        with self.assertRaisesRegex(ValueError,'qualified'):scales({'qualified':False},s)

    def test_reject_reordered_currents_and_nonphysical_assumptions(self):
        n=example_active_dbr().model_dump()
        for change in ({'current_density_a_m2':[3.,1.]},{'spontaneous_fraction':0.},{'carrier_lifetime_ns':0.},
                       {'sheet_gain_slope_m2_s':-1.},{'step_current_density_a_m2':-1.},{'trace_points':50}):
            with self.assertRaises(ValueError):DbrStudy.model_validate({**n,'active_model':{**n['active_model'],**change}})
