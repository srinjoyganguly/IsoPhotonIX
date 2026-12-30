import gzip
import io
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

from backend.material_fit import example_table
from backend.material_fit_export import fit_bundle
from scripts import wafer_si30 as m


class Specimen(unittest.TestCase):
    def test_inverse_limits(self):
        for d in ('14.3','110'):
            lo = m.lower('612',d,'5.5')
            self.assertEqual(lo['excluded'],d=='14.3')
            for r in (0.,.22,.37):
                for a in (611.5,612.5):
                    for k in (.95,1.05):
                        bound,error = m.derivatives(a,k*float(d),r)
                        self.assertGreaterEqual(bound,lo['minimum_pct'])
                        self.assertLess(error,1e-8)
        with self.assertRaises(ValueError):
            m.lower(1,0,1)

    def test_transfer(self):
        d = json.loads(gzip.decompress(m.PROTOCOL.with_name('wafer-si30.json.gz').read_bytes()))
        self.assertEqual(d['protocol'],m.f.digest(m.PROTOCOL))
        self.assertEqual(d['script'],m.f.digest(Path(m.__file__)))
        self.assertEqual(d['midpoint_nm'],list(range(745,820,10)))
        self.assertEqual([(v['nm'],v['um']) for v in d['rows'] if v['excluded']],[(830,14.3),(840,14.3)])
        for v in d['models'].values():
            self.assertEqual([sum(v[k]) for k in ('central','fixed','robust')],[8,2,0])

    def test_export(self):
        data = dict(table=example_table(),method='continuous-variable-projection',weighting='absolute-and-relative')
        with ZipFile(io.BytesIO(fit_bundle(data))) as z:
            for name in ('README.md','replay.ipynb'):
                self.assertIn(b'830 nm assignment is uncertain',z.read(name))
            rows = json.loads(z.read('reference.json'))['qualification']['series'][0]['rows']
            self.assertEqual([r['nm'] for r in rows],[800,810,820,830,840])
