"""Check measurements, intervals and replay without local solver dependencies."""
import csv
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from fastapi.testclient import TestClient
import numpy as np

from backend.app import app
from backend.material_comparison import compare_optical_tables as compare
from scripts import check_power_si30 as experiment


def numeric(table, q):
    return dict(wavelength_um=[.81],n=[table],k=[q/100000])


def exact_gate(bounds,throughout):
    # Units of 1e-7. Enumerate whole 1e-5 steps, where each endpoint lies.
    # At the discontinuity include the constraint approached from the right.
    intervals = []
    for q,radius in bounds:
        values = []
        lo,hi = max(0,q-radius),q+radius
        for j in range(lo,hi+1):
            tolerance = 5000 if j<=10 else min(5000,15*j)
            values.append((max(0,100*j-tolerance),100*j+tolerance))
        if lo<=10<hi:
            values.append((850,1150))
        l,h = zip(*values)
        intervals.append((max(l),min(h)) if throughout else (min(l),max(h)))
    left = max(a[0] for a in intervals)
    right = min(a[1] for a in intervals)
    return ([left/1e7,right/1e7] if left<=right else None,max(0,left-right)/1e7)


class Limits(unittest.TestCase):
    def test_decimal_contact_and_relative_floor(self):
        bins = [(0,0),(0,12),(10,0),(11,1),(11,0),(50,41),(110,100),
                (250,50),(332,2),(400,0),(500,0),(500,50),(600,50),(650,50)]
        for q,r in bins:
            for j,t in bins:
                row = compare(numeric(3.66,q),numeric(3.68,j),
                              k_step_left=2*r/1e5,k_step_right=2*t/1e5)['rows'][0]
                self.assertTrue(row['common_n_within_absolute_limit'])
                for key,limits in [('exact_k',[(q,0),(j,0)]),('rounded_k',[(q,r),(j,t)]),
                                   ('robust_k',[(q,r),(j,t)])]:
                    expected,gap = exact_gate(limits,key=='robust_k')
                    actual = row[key]['joint_interval']
                    if expected is None:
                        self.assertIsNone(actual)
                    else:
                        self.assertIsNotNone(actual)
                        for x,y in zip(expected,actual):
                            self.assertAlmostEqual(x,y,16)
                    self.assertAlmostEqual(row[key]['infeasible_gap'],gap,16)
        same = compare(numeric(1,600),numeric(1,600),k_step_left=.002)['rows'][0]
        self.assertIsNone(same['robust_k']['source_intervals'][0])
        self.assertIsNotNone(same['rounded_k']['joint_interval'])

    def test_invalid_input(self):
        s = numeric(1,17)
        for bad in (True,'0',-1,10**1000,None,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                compare(s,s,k_step_left=bad)
        with self.assertRaises(ValueError):
            compare(s,s|dict(k=[1.75e308]),k_step_right=1.e308)

    def test_provenance_and_reversal(self):
        data = experiment.load()
        s,j = data['schinke'],data['full']
        result = compare(s,j)
        original = compare(data['short'],s)
        self.assertEqual(result['published_bounds'],original['published_bounds'])
        self.assertEqual(original['published_uncertainty']['schinke_table_side'],'second')
        self.assertEqual(result['published_uncertainty']['independent_wavelengths'],4)
        for d in (dict(k=[.01]+j['k'][1:]),dict(temperature_K=300),dict(transcription='different'),
                  dict(transcription_sha256='incorrect'),dict(source=None),dict(room_temperature_reported=False)):
            report = compare(s,j|d)
            self.assertNotIn('published_bounds',report)
            self.assertNotIn('published_uncertainty',report)
        self.assertNotIn('published_bounds',compare(s|dict(temperature_K=300),j))
        rows = result['published_bounds']['rows']
        self.assertFalse(rows[0]['independent_of_oxide_calibration'])
        for key in ('at_295K','temperature_envelope'):
            self.assertEqual([r['wavelength_nm'] for r in rows if r[key]['minimum_power_gaps']['A']>0],[810,830])
            self.assertTrue(all(r[key]['possible_k']['joint_interval'] for r in rows))
            self.assertTrue(all(r[key]['robust_k']['joint_interval'] is None for r in rows))

    def test_boundary_solve_and_absorption(self):
        v = experiment.direct(1,np.array([0.]),.8,1.)
        np.testing.assert_allclose(v[:,0],[0.,1.,0.,1.],atol=1e-14,rtol=0.)
        data = experiment.load()
        receipt = json.loads(gzip.decompress(experiment.PLAN.with_name('power-si30.json.gz').read_bytes()))
        self.assertEqual(receipt['plan'],experiment.sha(experiment.PLAN))
        self.assertTrue(receipt['passed'])
        self.assertEqual(len(receipt['cases']),75)
        for d in (.05,.5,1.,8.,40.):
            report = compare(data['schinke'],data['short'],thickness_um=d)
            for row in report['published_bounds']['rows']:
                for source in ('schinke_295K','schinke_temperature_envelope','jellison'):
                    check = experiment.audit(row['wavelength_nm'],row[source],d)
                    self.assertTrue(check['passed'],check)


class Portable(unittest.TestCase):
    def test_api_export_detached_python_notebook_and_edits(self):
        data = experiment.load()
        payload = dict(left=data['schinke'],right=data['full'],k_step_left=1e-7,k_step_right=.001)
        expected = compare(**payload)
        url = '/api/materials/fit/'
        client = TestClient(app)
        result = client.post(url+'compare-tables',json=payload)
        self.assertEqual(result.status_code,200)
        self.assertEqual(result.json(),expected)
        self.assertEqual(client.post(url+'compare-tables',json=payload|dict(k_step_right=-1)).status_code,422)
        res = client.post(url+'export-comparison',json=payload)
        self.assertEqual(res.status_code,200)
        with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(io.BytesIO(res.content)) as archive:
            here = Path(temp)
            archive.extractall(temp)
            nb = json.loads(archive.read('compare.ipynb'))
            code = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
            self.assertTrue(code)
            self.assertEqual(json.loads(archive.read('reference.json'))['report'],expected)
            for edit in (False,True):
                if edit:
                    payload['right']['n'][0] += .01
                    (here/'inputs.json').write_text(json.dumps(payload))
                    expected = compare(**payload)
                    self.assertNotIn('published_bounds',expected)
                    self.assertEqual(client.post(url+'compare-tables',json=payload).json(),expected)
                for args in (['compare.py'],['-c',code]):
                    subprocess.run([sys.executable,'-B','-S',*args],cwd=temp,check=True,capture_output=True,
                                   env=dict(os.environ,PYTHONPATH=''))
                    result = here/'calculated.json'
                    self.assertEqual(json.loads(result.read_bytes()),expected)
                    result.unlink()
                    for name,n in [('rounding.csv',5),('silicon-power.csv',0 if edit else 10)]:
                        file = here/('calculated-'+name)
                        if not edit:
                            self.assertEqual(file.read_bytes(),archive.read(name))
                        rows = list(csv.DictReader(file.read_text().splitlines()))
                        self.assertEqual(len(rows),n)
                        self.assertTrue(all(None not in row and None not in row.values() for row in rows))
                        if n==10:
                            self.assertEqual(float(rows[2]['minimum_gap_A']),
                                             expected['published_bounds']['rows'][1]['at_295K']['minimum_power_gaps']['A'])
                        file.unlink()
