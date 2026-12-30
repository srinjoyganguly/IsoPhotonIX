"""The original complex port samples must survive offline compression."""
import gzip
import hashlib
import json
from pathlib import Path
import unittest

from backend.dataset_catalog import catalog, historical_report_bytes


class LayoutArchive(unittest.TestCase):
    def test_original_layout_reports_match_recorded_channels(self):
        root = Path(__file__).resolve().parents[1]
        base = root / "docs/verification"
        index = json.loads((base / "v012-calibrated-index.json").read_bytes())
        entries = catalog(root)
        for dim in ("2d","3d"):
            case = "layout-ports-"+dim
            view, = index[case]["recorded"]
            path = base / view["receipt"]
            row = entries[path.relative_to(root).as_posix()]
            self.assertEqual(row["role"], "historical native layout measurement")
            raw = gzip.decompress((root/row["lossless_offline_copy"]).read_bytes())
            self.assertEqual(hashlib.sha256(raw).hexdigest(), row["sha256"])
            self.assertEqual(historical_report_bytes(path), raw)
            result = json.loads(raw)
            self.assertEqual(result["case"], case)
            for key in ("channels","wavelength_um","s_real","s_imag","power"):
                self.assertEqual(view["report"][key], result[key])
            if dim == "2d":
                self.assertTrue(result["native_runs"]["cross32"]["parameters"]["design"])
