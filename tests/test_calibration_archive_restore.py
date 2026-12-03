import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from backend.dataset_catalog import cache_path, calibration_inventory, restore_arrays


class CalibrationArchiveRestore(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.name='docs/verification/v011-example-arrays.npz'
        self.original=self.root/self.name
        self.original.parent.mkdir(parents=True)
        self.payload=b'verified fixture for local recovery'
        self.original.write_bytes(self.payload)
        self.git('init','-q')
        self.git('add',self.name)
        self.git('-c','user.name=Archive Test','-c','user.email=archive@example.invalid','commit','-qm','pinned local fixture')
        self.row={'path':self.name,'sha256':hashlib.sha256(self.payload).hexdigest(),'bytes':len(self.payload),
                  'git_blob':self.git('rev-parse','HEAD:'+self.name),'regression_fixture':True}
        manifest=self.root/'docs/datasets/manifest.json';manifest.parent.mkdir()
        manifest.write_text(json.dumps({'baseline_commit':self.git('rev-parse','HEAD'),'entries':[],'external_entries':[self.row]}))
        self.original.unlink()

    def git(self,*args):
        return subprocess.check_output(['git',*args],cwd=self.root,text=True,stderr=subprocess.DEVNULL).strip()

    def test_history_and_cached_restore_preserve_existing_data(self):
        with patch('backend.dataset_catalog.urlopen',side_effect=AssertionError('unexpected network')):
            self.assertFalse(calibration_inventory(self.root)[0]['checkout_file_present'])
            self.assertEqual(list(restore_arrays(self.root,self.root,regression=True)),[self.original])
            self.assertEqual(self.original.read_bytes(),self.payload)
            self.original.unlink()
            cache=cache_path(self.root,self.row);cache.parent.mkdir(parents=True);cache.write_bytes(self.payload)
            self.assertTrue(calibration_inventory(self.root)[0]['cache_file_present'])
            with patch('backend.dataset_catalog.subprocess.Popen',side_effect=AssertionError('unexpected Git')):
                self.assertEqual(list(restore_arrays(self.root,self.root,identifier=self.name)),[self.original])
            self.original.write_bytes(b'different local result')
            with self.assertRaisesRegex(ValueError,'existing output'):
                list(restore_arrays(self.root,self.root,all_arrays=True))
            self.assertEqual(self.original.read_bytes(),b'different local result')

    def test_bad_cache_does_not_fall_back_or_publish(self):
        cache=cache_path(self.root,self.row);cache.parent.mkdir(parents=True);cache.write_bytes(b'damaged')
        with patch('backend.dataset_catalog.urlopen',side_effect=AssertionError('unexpected network')):
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                list(restore_arrays(self.root,self.root,all_arrays=True,download=True))
            self.assertFalse(self.original.exists())
            self.assertEqual(list(self.original.parent.iterdir()),[])

    def test_selection_is_bounded_to_the_existing_checkout_and_registered_ids(self):
        for args in ({},{'identifier':self.name,'all_arrays':True},{'identifier':'unregistered'}):
            with self.assertRaises(ValueError):list(restore_arrays(self.root,self.root,**args))
        with self.assertRaisesRegex(ValueError,'source checkout'):
            list(restore_arrays(self.root,self.root/'missing',all_arrays=True))
