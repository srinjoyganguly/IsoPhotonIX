"""Portable acquisition source reconstruction from a distribution without Git."""
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from backend.metric_grating_sources import BASE, SHARED
from backend.vendor_grating_sources import CASES,EXPORT,ROOT,SOURCE,TREE,project_files,sources,vendor_export


class FullGratingSources(unittest.TestCase):
    def test_plain_package_and_corrupt_project_member(self):
        project=project_files(ROOT)
        self.assertEqual(len(project),21)
        formatter='scripts/format_spectral_evidence.py'
        self.assertNotIn(formatter,project)
        indexes=json.loads((ROOT/BASE/'compact-40-members.json').read_bytes())
        with TemporaryDirectory() as stage:
            root=Path(stage)
            names={SOURCE,EXPORT,SHARED,BASE+'/compact-40-members.json',BASE+'/compact-40-export.json',
                   'scripts/rectilinear_grating_replay.py','CREDITS.md',
                   *[BASE+'/'+part+'.gz' for part in indexes['segments']],*project}
            for name in names:
                dst=root/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((ROOT/name).read_bytes())
            available,_=sources(root)
            self.assertEqual(len(available),68)
            self.assertEqual(sha256(available[formatter]).hexdigest(),
                             '45bfff2e424d0ea0e10a62c6bd9ec878f1171188efdd20c95097a85d563f677d')
            files={name:sha256(data).hexdigest() for name,data in sorted(available.items())}
            self.assertEqual(sha256(json.dumps(files,separators=(',',':')).encode()).hexdigest(),TREE)
            expected=json.loads((root/EXPORT).read_bytes())['cases']
            for case in CASES:
                blob=vendor_export(case,root)
                self.assertEqual(sha256(blob).hexdigest(),expected[case]['sha256'])
                with ZipFile(io.BytesIO(blob)) as zf:
                    members=json.loads(zf.read('manifest.json'))['files']
                    self.assertEqual(len(members),76)
                    self.assertTrue(all(sha256(zf.read(n)).hexdigest()==v for n,v in members.items()))
                    cfg=json.loads(zf.read('design.json'))
                    self.assertEqual(f"{cfg['geometry']}-{cfg['local_tooth_nm']}",case)
                    self.assertEqual(cfg['target'],'gpu')
            for name in ('phase_component_comparison','phase_stability_check'):
                path=root/'scripts'/(name+'.py')
                current=path.read_bytes()
                path.write_bytes(current+b' ')
                with self.assertRaisesRegex(ValueError,'historical source base differs'):
                    sources(root)
                path.write_bytes(current)
            worker=root/'scripts/metric_focusing_setup.py'
            worker.write_bytes(worker.read_bytes().replace(b'parameters',b'parameterX',1))
            with self.assertRaisesRegex(ValueError,'measured source differs'):
                vendor_export('tidy3d-40',root)

    def test_bounded_lossless_field_series(self):
        import gzip
        from backend.vendor_grating_sources import observation_body
        with TemporaryDirectory() as stage:
            root=Path(stage)
            body=b'{"actual_amplitude":-0.33175}'
            (root/"sample.json.gz").write_bytes(gzip.compress(body,mtime=0))
            self.assertEqual(observation_body(root,"sample.json",96),("sample.json.gz",body))
            (root/"sample.json").write_bytes(body)
            with self.assertRaisesRegex(ValueError,"competing"):
                observation_body(root,"sample.json",96)
            (root/"sample.json").unlink()
            (root/"sample.json.gz").write_bytes(gzip.compress(b"a"*2048))
            with self.assertRaisesRegex(ValueError,"Expanded"):
                observation_body(root,"sample.json",96)
