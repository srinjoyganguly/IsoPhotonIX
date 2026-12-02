import json
from pathlib import Path
import tempfile
import unittest

from backend.evidence import SPATIAL_INDEX, compact_index, gallery_index, import_reference


class GalleryTests(unittest.TestCase):
    source = Path(__file__).resolve().parents[1]/'docs/verification'/SPATIAL_INDEX

    def test_preview_preserves_samples_spectra_and_axis_endpoints(self):
        original = json.loads(self.source.read_bytes())
        preview = compact_index(self.source.read_bytes())
        self.assertEqual(compact_index(preview), preview)
        for key, group in json.loads(preview).items():
            self.assertEqual(group['series'], original[key]['series'])
            for small, full in zip(group['recorded'], original[key]['recorded'], strict=True):
                self.assertEqual(small['report'], full['report'])
                if not full.get('field'):
                    continue
                s, f = small['field'], full['field']
                xs = [f['horizontal_um'].index(x) for x in s['horizontal_um']]
                ys = [f['vertical_um'].index(y) for y in s['vertical_um']]
                self.assertEqual((xs[0],xs[-1],ys[0],ys[-1]), (0,len(f['horizontal_um'])-1,0,len(f['vertical_um'])-1))
                self.assertEqual(s['values'], [[f['values'][j][i] for i in xs] for j in ys])
                self.assertEqual(s['peak_abs'], f['peak_abs'])

    def test_optional_dataset_import_verification_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dest = import_reference(self.source, root)
            self.assertEqual(import_reference(self.source, root), dest)
            self.assertEqual(gallery_index(root/'missing',root), json.loads(self.source.read_bytes()))
            dest.write_bytes(b'keep my file')
            with self.assertRaises(ValueError):
                import_reference(self.source, root)
            self.assertEqual(dest.read_bytes(), b'keep my file')
            dest.unlink()
            dest.symlink_to(self.source)
            with self.assertRaises(OSError):
                import_reference(self.source, root)
