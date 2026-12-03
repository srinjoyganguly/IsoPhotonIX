"""Reference-plane scattering algebra, failure masks, and local measured model admission."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from fastapi.testclient import TestClient
from backend.app import app
from backend.compact_network import PHASE_CONVENTION,solve_circuit
from backend.circuit_models import network_bundle

ROOT=Path(__file__).resolve().parents[1]


def analytical(matrix,outwards,valid=None):
    a=np.asarray(matrix,dtype=complex)
    if a.ndim==2:a=np.repeat(a[None,:,:],2,axis=0)
    return dict(schema='isophotonix-compact-model',schema_version=1,name='Analytical fixture',
        normalization='unit-modal-power',phase_convention=PHASE_CONVENTION,basis_id='analytic-ey',
        ports=[dict(name=f'p{i+1}',outward=out,reference_plane_um=float(i),profile_id='uniform',
                    neff_real=[1.5,1.5],neff_imag=[0.,0.]) for i,out in enumerate(outwards)],
        source={'kind':'analytical','label':'Analytical model for verifying the network reduction'},
        wavelength_um=[1.5,1.6],valid_bin=valid or [True,True],s_real=a.real.tolist(),s_imag=a.imag.tolist())


def cascade(first,second,length=0.):
    return dict(schema='isophotonix-circuit',schema_version=1,models={'first':first,'second':second},
            instances=[{'id':'A','model':'first'},{'id':'B','model':'second'}],
            connections=[dict(a=['A','p2'],b=['B','p1'],length_um=length)],
            external_ports=[dict(name='west',endpoint=['A','p1']),dict(name='east',endpoint=['B','p2'])])


def feedback(loop):
    model=analytical([[.1,.15,.2],[.15,0,loop],[.2,loop,0]],['-x','+x','-x'])
    return dict(schema='isophotonix-circuit',schema_version=1,models={'T':model},instances=[dict(id='T',model='T')],
        connections=[dict(a=['T','p2'],b=['T','p3'],length_um=0.)],external_ports=[dict(name='west',endpoint=['T','p1'])])


def s_to_chain(s):
    a,b,c,d=s[0,0],s[0,1],s[1,0],s[1,1]
    return np.array([[1/c,-d/c],[a/c,b-a*d/c]])


def chain_to_s(t):
    a,b,c,d=t.ravel()
    return np.array([[c/a,d-c*b/a],[1/a,-b/a]])


class NetworkTests(unittest.TestCase):
    def test_matched_line_both_directions_and_loss(self):
        line=analytical([[0,1],[1,0]],['-x','+x'])
        line['ports'][0]['neff_imag']=line['ports'][1]['neff_imag']=[.02,.02]
        n=cascade(line,line,.7);out=solve_circuit(n)
        for k,w in enumerate(out['wavelength_um']):
            s=np.array(out['s_real'][k])+1j*np.array(out['s_imag'][k]);p=np.exp(2j*np.pi*(1.5+.02j)*.7/w)
            np.testing.assert_allclose(s,[[0,p],[p,0]],atol=1e-12)
            self.assertTrue(out['rows'][k]['passive']);self.assertEqual(out['phase_valid'][k],[[False,True],[True,False]])

    def test_independent_transfer_chain_and_measured_source(self):
        n=json.loads((ROOT/'examples/measured-gap-network.json').read_bytes());n['connections'][0]['length_um']=.375
        out=solve_circuit(n);m=n['models']['gap']
        self.assertEqual(m['source']['kind'],'native-job')
        for i,w in enumerate(out['wavelength_um']):
            s=np.array(m['s_real'][i])+1j*np.array(m['s_imag'][i]);t=s_to_chain(s)
            p=np.exp(2j*np.pi*m['ports'][0]['neff_real'][i]*.375/w)
            expected=chain_to_s(t@np.diag([1/p,p])@t)
            np.testing.assert_allclose(np.array(out['s_real'][i])+1j*np.array(out['s_imag'][i]),expected,atol=1e-12)

    def test_infinite_feedback_sum_and_unresolved_singular_pole(self):
        for r in (0.,.2,.3+.1j):
            out=solve_circuit(feedback(r))
            for k in range(2):
                self.assertAlmostEqual(out['s_real'][k][0][0]+1j*out['s_imag'][k][0][0],.1+2*.15*.2/(1-r))
        for r in (1.,1-1e-13):
            out=solve_circuit(feedback(r))
            self.assertEqual(out['valid_bin'],[False,False])
            self.assertEqual(out['rows'][0]['status'],'ill-conditioned')
            self.assertIsNone(out['s_real'][0]);self.assertIsNone(out['phase_valid'][0])
            self.assertIsNone(out['rows'][0]['passive'])

    def test_masks_grid_profile_and_distinct_port_ownership(self):
        m=analytical([[0,.7],[.7,0]],['-x','+x'])
        n=cascade(copy.deepcopy(m),copy.deepcopy(m));n['models']['first']['valid_bin'][0]=False
        n['models']['first']['s_real'][0]=n['models']['first']['s_imag'][0]=None
        out=solve_circuit(n)
        self.assertEqual(out['valid_bin'],[False,True])
        self.assertEqual(out['rows'][0]['status'],'masked')
        for change in (lambda v:v['models']['second']['wavelength_um'].__setitem__(1,1.61),
                       lambda v:v['models']['second'].update(basis_id='unknown'),
                       lambda v:v['models']['second']['ports'][0].update(profile_id='other'),
                       lambda v:v['models']['second']['ports'][0].update(outward='+x'),
                       lambda v:v['connections'][0].update(length_um=-1.),
                       lambda v:v['external_ports'].pop(),
                       lambda v:v['external_ports'][0].update(endpoint=['B','p2'])):
            changed=copy.deepcopy(n);change(changed)
            with self.assertRaises(ValueError):solve_circuit(changed)
        changed=copy.deepcopy(n);changed['models']['second']['ports'][0]['neff_real'][1]=1.51
        self.assertEqual(solve_circuit(changed)['valid_bin'],[False,False])

    def test_direct_nonreciprocal_active_response_reports_without_coercion(self):
        m=analytical([[.1,1.4],[.3,.2]],['-x','+x'])
        n=cascade(m,analytical([[0,1],[1,0]],['-x','+x']))
        out=solve_circuit(n);row=out['rows'][0]
        np.testing.assert_allclose(out['s_real'][0],m['s_real'][0],atol=1e-13)
        self.assertFalse(row['passive']);self.assertFalse(row['reciprocal'])
        self.assertGreater(row['maximum_singular_value'],1.)

    def test_http_python_and_notebook_bundle(self):
        n=feedback(.25+.1j);client=TestClient(app)
        r=client.post('/api/circuits/solve',json=n);self.assertEqual(r.status_code,200)
        self.assertEqual(r.json(),solve_circuit(n))
        bad=copy.deepcopy(n);bad['unexpected']='field'
        self.assertEqual(client.post('/api/circuits/solve',json=bad).status_code,422)
        z=client.post('/api/circuits/export',json=n);self.assertEqual(z.status_code,200)
        with zipfile.ZipFile(io.BytesIO(z.content)) as package:
            self.assertEqual(json.loads(package.read('network.json')),n)
            self.assertEqual(json.loads(package.read('reference.json')),r.json())
            self.assertIn('network.ipynb',package.namelist())
            compile(package.read('run.py'),'run.py','exec')
