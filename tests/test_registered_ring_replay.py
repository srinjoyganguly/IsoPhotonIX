import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.replay_registered_ring import acquire,certificate,export,interpreter,put


class RegisteredRingReplayTest(unittest.TestCase):
    def test_matching_outputs_are_reused_and_conflicts_are_preserved(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"nested/ring.json"
            put(p,b"first");put(p,b"first")
            with self.assertRaises(ValueError):put(p,b"other")
            self.assertEqual(p.read_bytes(),b"first")
            self.assertEqual(list(p.parent.iterdir()),[p])

    def test_kernel_venv_path_remains_distinct_from_the_native_interpreter(self):
        with tempfile.TemporaryDirectory() as t:
            fake=Path(t)/"bin/python";fake.parent.mkdir();fake.symlink_to(Path(sys.executable).resolve())
            with patch.dict(os.environ,{"ISOPHOTONIX_RING_PYTHON":str(fake)}):
                self.assertEqual(interpreter(),fake)
                self.assertNotEqual(interpreter().parent,Path(sys.executable).parent)

    def test_both_exports_select_the_same_native_target_and_material(self):
        with tempfile.TemporaryDirectory() as t:
            dest=Path(t);export(dest,20,"matched")
            script=(dest/"ring.py").read_text()
            book=json.loads((dest/"ring.ipynb").read_bytes())
            self.assertEqual(script,"".join(book["cells"][1]["source"]))
            self.assertIn('wall="matched"',script)
            self.assertIn('target="nvidia"',script)
            self.assertIn('fields["power_valid"]',"".join(book["cells"][2]["source"]))

    def test_long_duration_ports_export_requires_the_registered_finer_wall(self):
        with tempfile.TemporaryDirectory() as t:
            dst=Path(t)
            with self.assertRaises(ValueError):export(dst,20,"matched",2)
            export(dst,24,"matched",2)
            script=(dst/"ring.py").read_text()
            book=json.loads((dst/"ring.ipynb").read_bytes())
            self.assertIn('prepare(output, mesh=24, wall="matched", duration_scale=2)',script)
            self.assertEqual(script,"".join(book["cells"][1]["source"]))

    def test_require_a_registered_material_and_explicit_execution_target(self):
        self.assertTrue(certificate(20,"registered")["frozen_sources_sha256"])
        self.assertTrue(certificate(24,"registered")["frozen_sources_sha256"])
        self.assertEqual(certificate(24,"matched")["mesh"],24)
        with self.assertRaises(ValueError):certificate(22,"matched")
        with self.assertRaises(ValueError):acquire(".",target="cpu")


if __name__=="__main__":
    unittest.main()
