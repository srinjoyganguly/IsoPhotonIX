"""The public CSV must reproduce each native event time without counting the reused launch."""
import csv
import io
import json
import unittest

from scripts.export_ring_gpu_timings import EVIDENCE, export


class RingTimingExportTest(unittest.TestCase):
    def test_csv_matches_native_acquisition_sets_and_totals(self):
        output = io.StringIO()
        export(EVIDENCE, output)
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        expected = {}
        for source, records in [
            ("loaded-ring-x-registration.json", "native_acquisitions"),
            ("loaded-ring-direction.json", "timing"),
            ("ring-upper-response.json", "new_native_timings"),
        ]:
            entries = json.loads((EVIDENCE / source).read_bytes())[records]
            for stage, entry in entries.items():
                raw = entry.get("performance", entry)
                expected[(source, stage)] = (raw.get("id") or raw["acquisition_id"],
                                             raw.get("cuda_s") or raw["cuda_event_elapsed_seconds"])
        self.assertEqual(len(rows), len(expected))
        self.assertEqual(len({r["acquisition_id"] for r in rows}), len(expected))
        for row in rows:
            key = row["receipt"], row["stage"]
            self.assertEqual((row["acquisition_id"], float(row["cuda_event_elapsed_seconds"])), expected[key])
            self.assertEqual(int(row["cells"]), int(row["nx"]) * int(row["ny"]) * int(row["nz"]))
