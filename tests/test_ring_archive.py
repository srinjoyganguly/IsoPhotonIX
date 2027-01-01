"""The timing ledger and global stability decision must survive offline restoration."""
import gzip
import hashlib
import json
from pathlib import Path
import unittest

from backend.dataset_catalog import catalog, historical_report_bytes
from scripts.diagnose_ring_stability import rejection_for


class RingArchive(unittest.TestCase):
    def test_directional_worker_verifies_restored_bytes(self):
        from tempfile import TemporaryDirectory
        from scripts.run_ring_direction_campaign import verified_source
        from scripts.loaded_ring_x_registration import archive
        with TemporaryDirectory() as folder:
            stage = verified_source(Path(folder))
            for mesh in (20,24):
                _, path = archive(mesh)
                copy = stage/"docs/verification"/path.name
                self.assertEqual(copy.read_bytes(), historical_report_bytes(path))
            copy.write_bytes(copy.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError,"Extracted native source differs"):
                verified_source(Path(folder))

    def test_reciprocal_registration(self):
        from scripts.loaded_ring_x_registration import ROLES, archive, configuration, digest
        root = Path(__file__).resolve().parents[1]
        timing = json.loads(gzip.decompress((root/"docs/verification/v014-gpu-performance.json.gz").read_bytes()))
        cases = []
        for mesh in (20,24):
            _, path = archive(mesh)
            self.assertEqual(digest(path), timing["source_sha256"][path.name])
            cases.extend(configuration(mesh, role) for role in ROLES)
        # Pre-archive configuration fingerprint including both reference planes.
        self.assertEqual(hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest(),
                         "30263616257a43b1098a66fe95911945fffd53a12db3f58d5808e21a7aac0a4c")

    def test_original_measurements_and_rejection(self):
        root = Path(__file__).resolve().parents[1]
        base = root/"docs/verification"
        timing = json.loads(gzip.decompress((base/"v014-gpu-performance.json.gz").read_bytes()))
        for case,rejected in (("lumerical-r20-t3200",False), ("lumerical-r24-t3200",True), ("tidy3d-r16-t4800",False)):
            path = base/f"v014-ring3d-{case}-wall-tensor.json"
            entry = catalog(root)[path.relative_to(root).as_posix()]
            raw = gzip.decompress((root/entry["lossless_offline_copy"]).read_bytes())
            self.assertEqual(raw,historical_report_bytes(path))
            self.assertEqual(len(raw),entry["bytes"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(),timing["source_sha256"][path.name])
            self.assertEqual(bool(rejection_for(path)),rejected)
