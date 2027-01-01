"""Check the published coupon independently of the local spectral archive."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import check_benchmark_manifest as check


class Coupon(unittest.TestCase):
    def test_original_plot_and_measurement_identity(self):
        home = check.ROOT / "docs/verification"
        logical = home / "grating-xz-sampling.json"
        payload = check.calibration_bytes(logical)
        self.assertEqual(payload, check.calibration_bytes(logical.with_suffix(".json.gz")))
        digest = hashlib.sha256(payload).hexdigest()
        other = json.loads((home/"grating-xz-meep.json").read_bytes())
        self.assertEqual(digest, other["cuda_receipt_sha256"])
        plot = json.loads((home/"grating-xz-figure.json").read_bytes())
        self.assertEqual(digest, plot["source_SHA256"]["docs/verification/"+logical.name])

    def test_no_alias_or_unverified_archive(self):
        with tempfile.TemporaryDirectory() as base, patch.object(check, "ROOT", Path(base).resolve()):
            logical = check.ROOT/"docs/verification/grating-xz-sampling.json"
            logical.parent.mkdir(parents=True)
            packed = logical.with_suffix(".json.gz")
            packed.write_bytes(b"unverified")
            with self.assertRaises(ValueError):
                check.calibration_bytes(logical)
            with self.assertRaises(FileNotFoundError):
                check.calibration_bytes(logical.with_name("other.json"))
            logical.write_bytes(b"independently regenerated")
            self.assertEqual(check.calibration_bytes(logical), logical.read_bytes())
