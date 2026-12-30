"""The timing ledger and global stability decision must survive offline restoration."""
import gzip
import hashlib
import json
from pathlib import Path
import unittest

from backend.dataset_catalog import catalog, historical_report_bytes
from scripts.diagnose_ring_stability import rejection_for


class RingArchive(unittest.TestCase):
    def test_straight_and_bend_controls(self):
        base = Path(__file__).resolve().parents[1]/"docs/verification"
        for name, size, expected in (
                ("straight-registration-historical",26943,"858c96127605cd059f1a8cabb75f06b74ab74dccfdb2c53232fe5202aa44e0bd"),
                ("differential-bend-residual",23874,"1da00273dfa80a01ca1103d7a23c689cef0571da3599f888fb2d63a678b1f355")):
            with self.subTest(report=name):
                raw = gzip.decompress((base/(name+".json.gz")).read_bytes())
                self.assertEqual(len(raw),size)
                self.assertEqual(hashlib.sha256(raw).hexdigest(),expected)
                self.assertEqual(json.loads(raw)["protocol_sha256"],
                                 hashlib.sha256((base/(name+"-protocol.json")).read_bytes()).hexdigest())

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
