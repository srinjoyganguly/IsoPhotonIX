"""Native-coordinate linewidth, source qualification and portable control regressions."""
from copy import deepcopy
from io import BytesIO
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
from backend.resonance import C_UM_THZ, SKIND, inspect_spectrum, normalize_spectrum
from backend.resonance_io import inspection_bundle, recorded_catalog, recorded_spectrum


def spectrum(wavelength, power, mask=True):
    return {'schema':SKIND,'schema_version':1,'wavelength_um':list(wavelength),'power':list(power),
            'valid_bin':[mask]*len(wavelength),'source':{'label':'Independent passive control'}}


def principal(report):
    return max(report['features'],key=lambda f:f['prominence'] or 0)


def check_analytic(kind,irregular):
    f0, gamma = 193.382, .1729
    u = np.linspace(-20.19,20.83,2173)
    if irregular:
        u = u+.006*np.sin(np.arange(len(u))*.68)
    freq = f0+u*gamma
    peak = .07+.83/(1+4*u**2)
    power = peak if kind=='peak' else 1.-peak
    # Monotone ascending frequency maps to decreasing wavelength.
    doc = spectrum(C_UM_THZ/freq,power)
    a = principal(inspect_spectrum(doc,kind))
    assert a['flags']==[] and a['qualified_q'] is not None
    native_frequency = C_UM_THZ/np.array(a['center_neighbors_um'])
    assert max(native_frequency)>=f0>=min(native_frequency)
    np.testing.assert_allclose(a['frequency_thz'], f0, rtol=0, atol=max(np.diff(freq)))
    width=a['width']
    np.testing.assert_allclose(width['frequency_thz'],gamma,rtol=.01)
    np.testing.assert_allclose(a['qualified_q'],f0/gamma,rtol=.01)
    assert width['bracket_width_nm'][0]<=width['wavelength_nm']<=width['bracket_width_nm'][1]
    for c in (width['left'],width['right']):
        assert c['bracket_um'][0]<=c['wavelength_um']<=c['bracket_um'][1]
    direct={k:v for k,v in doc.items() if k!='wavelength_um'}
    direct['frequency_thz']=freq.tolist()
    np.testing.assert_allclose(principal(inspect_spectrum(direct,kind))['qualified_q'],a['qualified_q'],rtol=1e-10)


def check_flags_and_breaks_never_imply_qualified_linewidth():
    x=np.linspace(1.50,1.60,81)
    y=.04+.8/(1+((x-1.55)/.004)**2)
    tests=[(spectrum(x[::8],y[::8]),'coarse'),(spectrum(x,.4+.0001*y),'weak'),
           (spectrum(x,np.minimum(y,.50)),'plateau'),(spectrum(x,y,None),'unverified-bins'),
           (spectrum(x,y+4*(x-1.5)),'asymmetric-baseline')]
    broken=spectrum(x,y);broken['valid_bin'][36]=False;broken['power'][36]=None
    tests.append((broken,'mask-boundary'))
    for doc, expected in tests:
        f=principal(inspect_spectrum(doc))
        assert expected in f['flags'],(expected,f)
        assert f['qualified_q'] is None
    for f in inspect_spectrum(broken)['features']:
        assert not(f['segment_indices'][0]<=36<=f['segment_indices'][1])
    edge=inspect_spectrum(spectrum(x,np.linspace(0,1,len(x))))['features']
    assert len(edge)==1 and edge[0]['flags']==['edge'] and edge[0]['width'] is None
    assert inspect_spectrum(spectrum(x,[.5]*len(x)))['features']==[]


def check_close_doublet_and_distant_low_ripple():
    x=np.linspace(1.50,1.60,1601)
    line=lambda center,scale:1/(1+((x-center)/scale)**2)
    # Two equal passive lobes with a shallow valley. Both constituent poles are known.
    double=.04+.41*line(1.5487,.0018)+.41*line(1.5513,.0018)
    features=inspect_spectrum(spectrum(x,double))['features']
    assert len(features)==2 and all('overlap' in f['flags'] and f['qualified_q'] is None for f in features)
    # A distant small raised pedestal contains a tiny ripple.
    power=.01+.70*line(1.525,.0013)+.008*line(1.578,.011)+.0001*line(1.582,.0002)
    f=principal(inspect_spectrum(spectrum(x,power)))
    assert f['qualified_q'] and 'overlap' not in f['flags']


MUTATIONS = [
    lambda d:d.update(frequency_thz=d['wavelength_um']),
    lambda d:d['wavelength_um'].__setitem__(1,d['wavelength_um'][0]),
    lambda d:d['power'].__setitem__(1,-.1),
    lambda d:d['power'].__setitem__(1,float('nan')),
    lambda d:d['valid_bin'].__setitem__(1,1),
    lambda d:d.update(source={'label':''}),
    lambda d:d.update(schema_version=True),
]


def check_reverse_coordinates_preserve_rejected_sample_and_omitted_mask_unknown():
    doc=spectrum([1.,2.,3.,4.],[.1,None,.3,.4]);doc['valid_bin']=[True,False,None,True]
    backward=deepcopy(doc)
    for key in ('wavelength_um','power','valid_bin'):backward[key].reverse()
    assert normalize_spectrum(backward)==normalize_spectrum(doc)
    unknown=spectrum([1.,2.,3.],[.1,.8,.2]);del unknown['valid_bin']
    assert inspect_spectrum(unknown)['unverified_samples']==3


def check_native_catalog_and_standalone_replay(tmp_path):
    rows=recorded_catalog();assert set(r['id'] for r in rows)=={'ansys-r20','ansys-r24','tidy-r20','ansys-r20-dense'}
    d=recorded_spectrum('ansys-r20-dense')
    assert len(d['wavelength_um'])==1081 and set(d['valid_bin'])=={None}
    f=principal(inspect_spectrum(d));np.testing.assert_allclose(f['wavelength_um']*1000,1545.675,rtol=0,atol=.025)
    assert f['unbounded_valley_alert'] and f['flags']==['unverified-bins'] and f['qualified_q'] is None
    with ZipFile(BytesIO(inspection_bundle(d))) as z:z.extractall(tmp_path)
    p=subprocess.run([sys.executable,'run.py'],cwd=tmp_path,capture_output=True,check=True,text=True)
    expected=json.loads((tmp_path/'reference.json').read_bytes())
    assert json.loads(p.stdout)==expected
    notebook=json.loads((tmp_path/'inspection.ipynb').read_bytes())
    assert ''.join(notebook['cells'][-1]['source'])==(tmp_path/'run.py').read_text()


class SpectralInspection(unittest.TestCase):
    def test_passive_lines(self):
        for sense in ('peak','dip'):
            for irregular in (False,True):
                with self.subTest(sense=sense, irregular=irregular): check_analytic(sense,irregular)

    def test_feature_flags(self):
        check_flags_and_breaks_never_imply_qualified_linewidth()

    def test_doublet_and_remote_ripple(self):
        check_close_doublet_and_distant_low_ripple()

    def test_coordinate_and_mask_validation(self):
        for mutate in MUTATIONS:
            with self.subTest(case=mutate.__code__.co_firstlineno):
                doc=spectrum([1.,2.,3.],[.1,.3,.2]);mutate(doc)
                with self.assertRaises(ValueError):inspect_spectrum(doc)
        check_reverse_coordinates_preserve_rejected_sample_and_omitted_mask_unknown()

    def test_exact_crossing_bounds_and_complexity_limits(self):
        d=spectrum([1.+i*.01 for i in range(9)],[0,0,.5,.75,1,.75,.5,0,0])
        f=principal(inspect_spectrum(d))
        self.assertEqual(f['width']['left']['indices'],[2,2])
        self.assertEqual(f['width']['right']['indices'],[6,6])
        self.assertIsNotNone(f['qualified_q'])
        many=spectrum(list(range(1,2048)),[i%2 for i in range(2047)])
        with self.assertRaisesRegex(ValueError,'candidate features'):
            inspect_spectrum(many)
        d['external_url']='untrusted'
        with self.assertRaisesRegex(ValueError,'Unknown power-spectrum fields'):
            inspect_spectrum(d)

    def test_http_inspection_and_export_error_paths(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from backend.resonance_api import resonance_router
        app=FastAPI()
        def no_job(_):
            raise AssertionError('Source-independent postprocessing touched a job manager.')
        app.include_router(resonance_router(no_job))
        with TestClient(app) as c:
            base='/api/analysis/resonances'
            doc=c.get(base+'/recorded/ansys-r20-dense').json()
            r=c.post(base+'/inspect',json=doc)
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.json()['inspection'],inspect_spectrum(doc))
            self.assertEqual(c.post(base+'/inspect?kind=invalid',json=doc).status_code,422)
            self.assertEqual(c.get(base+'/recorded/ansys-r20?channel=phase').status_code,422)
            self.assertEqual(c.post(base+'/inspect',content='invalid').status_code,415)
            self.assertEqual(c.post(base+'/export',json={**doc,'power':[0]}).status_code,422)
            download=c.post(base+'/export?kind=dip',json=doc)
            self.assertEqual(download.status_code,200)
            with ZipFile(BytesIO(download.content)) as z:
                self.assertEqual(json.loads(z.read('reference.json')),inspect_spectrum(doc,'dip'))

    def test_frozen_spectra_are_complete(self):
        import gzip
        from unittest.mock import patch
        from backend import resonance_io
        name='examples/measured-ring-powers.json.gz'
        packed=(resonance_io.ROOT/name).read_bytes()
        raw=gzip.decompress(packed)
        with TemporaryDirectory() as folder, patch.object(resonance_io,'ROOT',Path(folder)):
            dest=Path(folder)/name
            dest.parent.mkdir()
            for bad in (packed[:-2], gzip.compress(raw+b' '), gzip.compress(raw[:-1]+b' ')):
                dest.write_bytes(bad)
                with self.assertRaises(ValueError):
                    recorded_catalog()
            dest.write_bytes(packed)
            for row in recorded_catalog():
                for channel in row['channels']:
                    self.assertEqual(len(recorded_spectrum(row['id'],channel)['power']),row['sample_count'])

    def test_catalog_and_portable_python(self):
        with TemporaryDirectory() as folder:
            check_native_catalog_and_standalone_replay(Path(folder))


if __name__=='__main__':
    unittest.main()
