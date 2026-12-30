import concurrent.futures
from io import BytesIO
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.dataset_catalog import cache_path, catalog, fetch, historical_report_bytes, restore_arrays

ROOT = Path(__file__).resolve().parents[1]
ID = 'docs/verification/component-library-mobile.png'


class DatasetCatalogTests(unittest.TestCase):
    def test_per_entry_revision_selects_published_optics_checkpoint(self):
        path = self.root / 'docs/datasets/manifest.json'
        document = json.loads(path.read_bytes())
        row = document['external_entries'][0]
        row['revision'] = '2' * 40
        path.write_text(json.dumps(document))
        selected = catalog(self.root)[row['path']]
        self.assertEqual(selected['revision'], row['revision'])
        self.assertTrue(selected['url'].endswith('/' + row['revision'] + '/' + row['path']))
        row['revision'] = 'main'
        path.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, 'immutable'):
            catalog(self.root)

    def test_original_studio_images_use_the_registered_evidence_folder(self):
        path = self.root / 'docs/datasets/manifest.json'
        document = json.loads(path.read_bytes())
        row = document['external_entries'][0]
        for name, allowed in (('frontend/evidence/guide-profile.png', True),
                              ('frontend/src/guide-profile.png', False),
                              ('frontend/evidence/../guide-profile.png', False),
                              ('frontend/evidence/guide-profile.js', False)):
            with self.subTest(name=name):
                row['path'] = name
                path.write_text(json.dumps(document))
                if allowed:
                    self.assertEqual(catalog(self.root)[name]['path'], name)
                else:
                    with self.assertRaisesRegex(ValueError, 'identity'):
                        catalog(self.root)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / 'retrieved'
        import hashlib
        self.data = b'finite verified reference'
        manifest = {'baseline_commit': '1' * 40, 'entries': [],
                    'external_entries': [{'path': ID, 'bytes': len(self.data),
                                          'sha256': hashlib.sha256(self.data).hexdigest()}]}
        target = self.root / 'docs/datasets'
        target.mkdir(parents=True)
        (target / 'manifest.json').write_text(json.dumps(manifest))

    def test_historical_report_uses_verified_cache_without_network(self):
        name = 'docs/verification/old.json'
        manifest = self.root / 'docs/datasets/manifest.json'
        document = json.loads(manifest.read_text())
        document['external_entries'][0]['path'] = name
        manifest.write_text(json.dumps(document))
        row = catalog(self.root)[name]
        cache = cache_path(self.root, row)
        cache.parent.mkdir(parents=True)
        cache.write_bytes(self.data)
        with patch('backend.dataset_catalog.__file__', str(self.root/'backend/dataset_catalog.py')),              patch('backend.dataset_catalog.urlopen', side_effect=AssertionError('unexpected network')):
            self.assertEqual(historical_report_bytes(self.root/name), self.data)
            cache.write_bytes(b'changed' + self.data[7:])
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                historical_report_bytes(self.root/name)
            cache.unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'datasets restore'):
                historical_report_bytes(self.root/name)
            self.assertIsNone(historical_report_bytes(self.root/'docs/verification/unknown.json'))

    def test_restore_packed_measurements_without_git_or_network(self):
        name='docs/verification/measured.json'
        manifest=self.root/'docs/datasets/manifest.json'
        spec=json.loads(manifest.read_bytes())
        spec['external_entries'][0].update(path=name,lossless_offline_copy=name+'.gz')
        manifest.write_text(json.dumps(spec))
        original=self.root/name
        original.parent.mkdir()
        packed=Path(str(original)+'.gz')
        packed.write_bytes(gzip.compress(self.data))
        with patch('backend.dataset_catalog.urlopen',side_effect=AssertionError('unexpected network')):
            self.assertEqual(list(restore_arrays(self.root,self.root,identifier=name)),[original])
            self.assertEqual(original.read_bytes(),self.data)
            original.unlink()
            packed.write_bytes(gzip.compress(self.data+b'x'))
            with self.assertRaisesRegex(ValueError,'exceeds'):
                list(restore_arrays(self.root,self.root,identifier=name))
            self.assertFalse(original.exists())

    def checkout_archive(self):
        # A wheel provides the manifest. Only the separate checkout has this archive.
        checkout = self.root/'shallow'
        name = 'docs/verification/measurement.json'
        path = self.root/'docs/datasets/manifest.json'
        spec = json.loads(path.read_bytes())
        spec['external_entries'][0].update(path=name, lossless_offline_copy=name+'.gz')
        path.write_text(json.dumps(spec))
        original = checkout/name
        original.parent.mkdir(parents=True)
        packed = checkout/(name+'.gz')
        packed.write_bytes(gzip.compress(self.data))
        self.enterContext(patch('backend.dataset_catalog.urlopen', side_effect=AssertionError('unexpected network')))
        self.enterContext(patch('backend.dataset_catalog.subprocess.check_output', side_effect=AssertionError('unexpected Git')))
        return original, packed, lambda: list(restore_arrays(self.root, checkout, identifier=name))

    def test_installed_manifest_can_use_checkout_archive(self):
        original, packed, restore = self.checkout_archive()
        self.assertEqual(restore(), [original])
        self.assertEqual(original.read_bytes(), self.data)
        packed.unlink()
        self.assertEqual(restore(), [original])

    def test_invalid_checkout_archive_never_published(self):
        original, packed, restore = self.checkout_archive()
        for raw in (gzip.compress(b'z'*len(self.data)), gzip.compress(self.data+b'x'),
                    gzip.compress(self.data)[:-2], b'bad gzip', gzip.compress(self.data) + bytes(65536)):
            with self.subTest(raw=raw):
                packed.write_bytes(raw)
                with self.assertRaises(ValueError):
                    restore()
                self.assertEqual(list(original.parent.iterdir()), [packed])

    def test_checkout_archive_requires_direct_owned_file(self):
        original, packed, restore = self.checkout_archive()
        with patch('backend.dataset_catalog.os.getuid', return_value=os.getuid()+1):
            with self.assertRaisesRegex(ValueError, 'owned'):
                restore()
        other = self.root/'other.gz'
        os.link(packed, other)
        with self.assertRaisesRegex(ValueError, 'link'):
            restore()
        packed.unlink()
        packed.symlink_to(other)
        with self.assertRaises(OSError):
            restore()
        self.assertEqual(list(original.parent.iterdir()), [packed])
        self.assertEqual(gzip.decompress(other.read_bytes()), self.data)

    def test_indirect_checkout_directory_is_refused(self):
        original, packed, restore = self.checkout_archive()
        target = self.root/'elsewhere'
        original.parent.rename(target)
        original.parent.symlink_to(target, target_is_directory=True)
        with self.assertRaises((ValueError, OSError)):
            restore()
        self.assertEqual(list(target.iterdir()), [target/packed.name])

    def test_installed_manifest_has_known_entry_and_unique_ids(self):
        row = catalog(ROOT)[ID]
        self.assertEqual(row['bytes'], 612338)
        self.assertIn('/' + row['revision'] + '/' + ID, row['url'])

    def test_native_ring_audit_restores_without_checkout_history(self):
        self.restore_verified('ring-substructure-native-audit',
                              '43417f85fe5692545403c7b3dd980727329ef8bb4b2baae2e9deaa7cb30192c6')

    def test_compact_meep_restores_without_checkout_history(self):
        self.restore_verified('finite-fiber-compact-meep',
                              'f434da9d2b97b6259c0626654e2f408efb050496bfc4e2cd6bdfe439ff86f416')

    def test_guide_windows_restore_without_checkout_history(self):
        self.restore_verified('guide-sheet-final-cycles',
                              '384f3d4a51cf1ecdb60bcee005e18b51ceb93c6bdbaeba622c6c53b2834d0baf')

    def restore_verified(self, study, expected):
        from backend.dataset_catalog import restore_arrays
        from hashlib import sha256
        from workbench_build import FILES
        name=f'docs/verification/{study}.json'
        self.assertIn(name+'.gz',FILES)
        (self.root/'docs/verification').mkdir(exist_ok=True)
        with patch('backend.dataset_catalog.urlopen',side_effect=AssertionError('unexpected network')), \
             patch('backend.dataset_catalog.subprocess.check_output',side_effect=AssertionError('unexpected Git')):
            path,=restore_arrays(ROOT,self.root,identifier=name)
        self.assertEqual(sha256(path.read_bytes()).hexdigest(),expected)

    def test_historical_support_membership_cache_types_and_preserved_timing_sources(self):
        import hashlib
        rows=[r for r in catalog(ROOT).values() if r.get('collection')=='historical-validation-support']
        proof=json.loads((ROOT/'docs/verification/historical-support-recovery.json').read_bytes())
        names=sorted(r['path'] for r in rows)
        self.assertEqual(hashlib.sha256(('\n'.join(names)+'\n').encode()).hexdigest(),proof['cohort_list_sha256'])
        self.assertEqual(sum(r['bytes'] for r in rows),proof['original_bytes'])
        ledger=json.loads(gzip.decompress((ROOT/'docs/verification/v014-gpu-performance.json.gz').read_bytes()))['source_sha256']
        for row in rows:
            name=Path(row['path'])
            self.assertNotIn(name.name,ledger)
            folder='archived-figures' if name.suffix=='.svg' else 'archived-receipts'
            self.assertEqual(cache_path(ROOT,row),ROOT/'datasets'/folder/(row['sha256']+name.suffix))

    def test_concurrent_readers_recover_verified_file_without_second_download(self):
        source = self.root / 'source'
        source.write_bytes(self.data)
        def get(_):
            return fetch(self.root, ID, self.out, local_source=source)
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            self.assertEqual(list(pool.map(get, range(15))), [self.out] * 15)
        source.unlink()
        self.assertEqual(get(0), self.out)
        self.assertEqual(self.out.read_bytes(), self.data)
        self.assertEqual(list(self.root.glob('.isophotonix-reference-*')), [])

    def test_corrupt_short_and_oversize_transfers_leave_no_output(self):
        for content in (self.data[:-1], self.data + b'x', b'x' * len(self.data)):
            with self.subTest(content=content), patch('backend.dataset_catalog.urlopen', return_value=BytesIO(content)):
                with self.assertRaises(ValueError):
                    fetch(self.root, ID, self.out)
                self.assertFalse(self.out.exists())
                self.assertEqual(list(self.root.glob('.isophotonix-reference-*')), [])

    def test_preserves_existing_output_and_refuses_links_and_unknown_ids(self):
        self.out.write_bytes(b'previous result')
        with self.assertRaises(ValueError):
            fetch(self.root, ID, self.out)
        self.assertEqual(self.out.read_bytes(), b'previous result')
        link = self.root / 'alias'
        link.symlink_to(self.out)
        with self.assertRaises(OSError):
            fetch(self.root, ID, link)
        with self.assertRaises(ValueError):
            fetch(self.root, 'unregistered', self.root/'new')
        self.assertEqual(self.out.read_bytes(), b'previous result')
