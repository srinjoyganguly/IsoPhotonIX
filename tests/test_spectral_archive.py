"""Authenticate both current and historical serializations in a clean tree."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.format_spectral_evidence import historical_bytes


class SpectralArchive(unittest.TestCase):
    def test_packed_and_restored_inputs(self):
        folder = Path(__file__).resolve().parents[1]/"docs/verification"
        records = json.loads((folder/"numerical-vector-format.json").read_bytes())["files"]
        with TemporaryDirectory() as tmp:
            for row in records:
                path = folder/row["path"]
                original = historical_bytes(path,row)
                packed = path.with_suffix(".json.gz")
                if packed.exists():
                    dest = Path(tmp)/path.name
                    archive = dest.with_suffix(".json.gz")
                    archive.write_bytes(packed.read_bytes())
                    self.assertEqual(historical_bytes(dest,row),original)
                    dest.write_bytes(b"{}")
                    with self.assertRaises(ValueError):
                        historical_bytes(dest,row)
                    dest.unlink()
                    archive.write_bytes(gzip.compress(b"{}"))
                    with self.assertRaises(ValueError):
                        historical_bytes(dest,row)
