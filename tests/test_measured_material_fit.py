"""Regression checks for measured optical constants, original-design evidence and portable material fits."""
from copy import deepcopy
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
import numpy as np
from pydantic import ValidationError

from backend.adapters.meep_causal_film import film_fill
from backend.causal_film import example_film
from backend.geometry_draft import evaluate_material
from backend.material_fit import FitRequest, example_table, film_from_fit, fit_optical_table, original_material
from backend.material_fit_export import fit_bundle
from backend import material_fit_api as api
from backend.material_fit_export import with_qualification
from backend.project import normalize_project


class MeasuredMaterialTests(unittest.TestCase):
    def test_silicon_transfer_requires_the_registered_model(self):
        inputs=dict(table=example_table(),method='continuous-variable-projection',weighting='absolute-and-relative')
        report=api.preview(inputs)
        from isophotonix import materials
        self.assertEqual(materials.fit_optical_table(inputs),report)
        self.assertTrue(report['qualified'])
        series,=report['qualification']['series']
        self.assertEqual((series['central'],series['endpoints']),(5,4))
        self.assertEqual([r['nm'] for r in series['rows'] if not r['both_endpoints']],[800])
        self.assertEqual(report['qualification']['band_um'],[.8,.96])
        for key,value in (('max_poles',1),('weighting','absolute'),('limits',{})):
            changed=with_qualification({**report,key:value})
            self.assertEqual(changed['qualification']['state'],'no_record')
            self.assertFalse(changed['qualification']['series'])
        for change in ('poles','training','checks','band'):
            altered=deepcopy(report)
            if change=='poles':
                altered['material']['poles'][0]['delta_epsilon']*=1.01
            if change=='training':
                altered['samples'][1]['held_out']=False
            if change=='checks':
                altered['checks']['abs_k']=False
            if change=='band':
                altered['material']['valid_band_um']=[.7,1.]
            blocked=with_qualification(altered)['qualification']
            self.assertEqual(blocked['state'],'unverified')
            self.assertFalse(blocked['series'])
            self.assertNotIn('archived_series',blocked)
        # Same source label with edited samples is a distinct input.
        edited=deepcopy(inputs)
        edited['table']['n'][1]+=.0001
        self.assertEqual(api.preview(edited)['qualification']['state'],'no_record')
        relabelled=deepcopy(inputs)
        relabelled['table']['temperature_K']=300
        self.assertEqual(api.preview(relabelled)['qualification']['state'],'no_record')
        # The installed Green control uses a different band from the forecast.
        green=api.preview({'table':example_table('green-300K')})['qualification']
        self.assertEqual(green['state'],'no_record')
        self.assertIn('different source grid',green['message'])

    def test_failed_external_fit_export_replay_and_integrity(self):
        inputs=dict(table=example_table('jellison-room-temperature'),
                    method='continuous-variable-projection',weighting='absolute-and-relative')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            with zipfile.ZipFile(io.BytesIO(api.export(inputs).body)) as z:
                z.extractall(path)
            saved=json.loads((path/'reference.json').read_bytes())
            self.assertFalse(saved['qualified'])
            wang=json.loads(gzip.decompress((path/'docs/verification/silicon-transfer-295.json.gz').read_bytes()))
            frozen=wang['transfer']['jellison-room-temperature.json']['fit']
            # BLAS implementations can move a pole beyond the registered identity
            # threshold. Independently check which evidence may be shown locally.
            local=saved['material']
            def values(m):
                return [m['epsilon_inf']]+[p[k] for p in m['poles'] for k in sorted(frozen['poles'][0])]
            matched=np.allclose(values(local),values(frozen),rtol=1e-7,atol=1e-10)
            q=saved['qualification']
            self.assertEqual(q['state'],'matched' if matched else 'unverified')
            if matched:
                self.assertNotIn('archived_series',q)
            else:
                self.assertEqual(q['series'],[])
            series=q['series'] if matched else q['archived_series']
            self.assertEqual([(s['central'],s['endpoints'],len(s['rows'])) for s in series],
                             [(4,1,11),(4,0,9),(0,0,1)])
            for s in series:
                for row in s['rows']:
                    expected=evaluate_material(saved['material'],row['nm']/1000)['k']
                    self.assertAlmostEqual(expected,row['predicted_k'],places=8)
            registered=deepcopy(saved)
            registered['material'].update({k:deepcopy(frozen[k]) for k in ('epsilon_inf','poles')})
            self.assertEqual(with_qualification(registered)['qualification']['series'],series)
            # Observed Nehalem gamma. Preserve both the measured failure and the
            # distinction between the historical scores and a local reproduction.
            registered['material']['poles'][0]['gamma_per_um']=0.009238301255635552
            different=with_qualification(registered)['qualification']
            self.assertEqual(different['state'],'unverified')
            self.assertEqual(different['series'],[])
            self.assertEqual(different['archived_series'],series)
            self.assertIn('archived fit only',different['message'])
            def run():
                return subprocess.run([sys.executable,'-B','replay.py','--output','checked.json'],
                                      cwd=path,capture_output=True,text=True,timeout=60)
            result=run()
            self.assertEqual(result.returncode,0,result.stderr)
            output=json.loads(result.stdout)
            self.assertTrue(output['matches_saved_fit'])
            self.assertEqual(len(output['transfer_counts']),3 if matched else 0)
            self.assertEqual(len(output['archived_transfer_counts']),0 if matched else 3)
            self.assertEqual(json.loads((path/'checked.json').read_bytes())['qualification'],saved['qualification'])
            forecast=path/'docs/verification/silicon-midpoints-forecast.json.gz'
            forecast.write_bytes(forecast.read_bytes()+b' ')
            self.assertIn('Changed original file',run().stderr)

    def test_original_table_fail_closed_and_independent_fixed_control(self):
        inputs={'table':example_table()}
        result=fit_optical_table(inputs)
        self.assertFalse(result['qualified'])
        self.assertFalse(result['checks']['relative_k'])
        self.assertTrue(result['checks']['abs_n'])
        with self.assertRaisesRegex(ValueError,'explicitly'):
            film_from_fit(inputs)
        green=fit_optical_table({'table':example_table('green-300K')})
        self.assertTrue(green['qualified'])

    def test_fixed_coefficients_independent_of_withheld_observations(self):
        table=example_table()
        before=fit_optical_table({'table':table})
        for i,s in enumerate(before['samples']):
            if s['held_out']:
                table['n'][i]+=0.11
                table['k'][i]=table['k'][i]*2
        after=fit_optical_table({'table':table})
        self.assertEqual(before['material']['epsilon_inf'],after['material']['epsilon_inf'])
        self.assertEqual(before['material']['poles'],after['material']['poles'])
        self.assertNotEqual(before['table_sha256'],after['table_sha256'])
        self.assertGreater(after['held_out_errors']['max_abs_n'],.1)

    def test_fixed_oscillator_dictionary_recovers_held_out_complex_index(self):
        waves=np.linspace(.8,.96,17)
        p=1.30/waves.min();g=.012*p;f=1/waves
        n=np.sqrt(2.13+1.56*p**2/(p*p-f*f-1j*g*f))
        values={'wavelength_um':waves.tolist(),'n':n.real.tolist(),'k':n.imag.tolist(),'name':'Manufactured oscillator','source':'Analytical control'}
        result=fit_optical_table({'table':values,'max_poles':1})
        self.assertTrue(result['qualified'])
        self.assertLess(result['held_out_errors']['max_abs_n'],1e-10)
        self.assertLess(result['held_out_errors']['max_abs_k'],1e-10)
        quiet={**values,'n':[1.]*len(waves),'k':[0.]*len(waves)}
        self.assertIsNone(fit_optical_table({'table':quiet,'max_poles':1})['checks']['relative_k'])

    def test_material_identity_model_settings_provenance_and_edits(self):
        inputs={'table':example_table()}
        fit=fit_optical_table(inputs)
        variant=fit_optical_table({**inputs,'weighting':'absolute-and-relative'})
        self.assertNotEqual(fit['material']['id'],variant['material']['id'])
        project=film_from_fit(inputs,allow_failed_fit=True,interface_sampling='tangential-cell-average')
        raw=project.model_dump()
        self.assertTrue(raw['material_fit']['exploratory_override'])
        self.assertTrue(original_material(normalize_project(raw))['current_material_matches_original'])
        self.assertEqual(project.compile().interface_sampling,'tangential-cell-average')
        changed=deepcopy(raw);changed['geometry']['materials'][0]['poles'][0]['delta_epsilon']*=.99
        current=changed['geometry']['materials'][0]
        changed['geometry']['objects'][0]['refractive_index']=evaluate_material(current,current['reference_wavelength_um'])['n']
        self.assertFalse(original_material(normalize_project(changed))['current_material_matches_original'])
        altered=deepcopy(raw);altered['material_fit']['inputs']['table']['n'][2]+=.03
        self.assertFalse(original_material(normalize_project(altered))['current_material_matches_original'])
        self.assertNotIn('interface_sampling',example_film().model_dump())
        self.assertNotIn('material_fit',normalize_project(example_film().model_dump()).model_dump())

    def test_physical_ranges_tables_and_intersection(self):
        table=example_table()
        for change in ({'k':[-1.]*len(table['k'])},{'n':table['n'][:-1]},
                       {'wavelength_um':table['wavelength_um'][::-1]},{'n':[float('nan')]*len(table['n'])}):
            with self.assertRaises(ValidationError):
                FitRequest(table={**table,**change})
        with self.assertRaisesRegex(ValueError,'explicit boolean'):
            film_from_fit({'table':table},allow_failed_fit='false')
        with self.assertRaisesRegex(ValueError,'two wavelength'):
            film_from_fit({'table':table},allow_failed_fit=True,wavelengths=[])
        with self.assertRaisesRegex(ValueError,'band'):
            film_from_fit({'table':table},allow_failed_fit=True,wavelengths=(.75,.95))
        for r in (128,160,256,320):
            for shift in (0.,.5):
                pos=(np.arange(-250,251)+shift)/r
                fraction=np.array([film_fill(z,.35,1/r) for z in pos])
                self.assertAlmostEqual(float(fraction.sum())/r,.35,13)
                self.assertTrue(all(0<=v<=1 for v in fraction))
                self.assertLess(max(abs(film_fill(z,.35,1/r)-film_fill(-z,.35,1/r)) for z in pos),1.e-13)

    def test_bundle_replays_offline_and_rejects_modified_original(self):
        bundle=fit_bundle({'table':example_table('green-300K')})
        with tempfile.TemporaryDirectory() as directory:
            with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
                archive.extractall(directory)
            path=Path(directory)
            output=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,'.');from replay import replay;assert replay()[1]"],
                                  cwd=path,capture_output=True,text=True)
            self.assertEqual(output.returncode,0,output.stderr)
            with (path/'samples.csv').open('ab') as out:out.write(b' ')
            result=subprocess.run([sys.executable,'replay.py'],cwd=path,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Changed original file',result.stderr)
