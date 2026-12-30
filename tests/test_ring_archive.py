"""The timing ledger and global stability decision must survive offline restoration."""
import gzip
import hashlib
import json
from pathlib import Path
import unittest

from backend.dataset_catalog import catalog, historical_report_bytes
from scripts.diagnose_ring_stability import rejection_for


class RingArchive(unittest.TestCase):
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
