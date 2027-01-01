"""The public CSV must reproduce each native event time without counting the reused launch."""
import csv
import gzip
import io
import json
import unittest

from scripts.export_ring_gpu_timings import EVIDENCE, export


class RingTimingExportTest(unittest.TestCase):
    def test_csv_matches_native_acquisition_sets_and_totals(self):
        output = io.StringIO()
        export(EVIDENCE, output)
        self.assertEqual((EVIDENCE / "ring-gpu-acquisitions.csv").read_bytes(), output.getvalue().encode())
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        expected = {}
        for source, records in [
            ("loaded-ring-x-registration.json", "native_acquisitions"),
            ("loaded-ring-direction.json", "timing"),
            ("ring-upper-response.json", "new_native_timings"),
        ]:
            path=EVIDENCE/source
            raw=path.read_bytes() if path.is_file() else gzip.decompress((EVIDENCE/(source+".gz")).read_bytes())
            entries=json.loads(raw)[records]
            for stage, entry in entries.items():
                raw = entry.get("performance", entry)
                expected[(source, stage)] = (raw.get("id") or raw["acquisition_id"],
                                             raw.get("cuda_s") or raw["cuda_event_elapsed_seconds"])
        for source in ("ring-smooth-control.json", "ring-gentle-control.json"):
            families=json.loads((EVIDENCE/source).read_bytes())["families"]
            for family,group in families.items():
                for stage,raw in group["timing"].items():
                    if source=="ring-gentle-control.json" and stage=="ref":
                        continue
                    expected[source,f"{family}-{stage}"]=raw["acquisition_id"],raw["cuda_event_elapsed_seconds"]
        for holdout in (EVIDENCE/"ring-phase-holdout.json",EVIDENCE/"ring-vertical-device.json",EVIDENCE/"ring-vertical-r20-device.json",EVIDENCE/"ring-matched-wall-device.json",EVIDENCE/"ring-matched-wall-r24-device.json",EVIDENCE/"ring-r28-device.json",EVIDENCE/"ring-r24-duration.json",EVIDENCE/"ring-frequency-azimuth-original.json",EVIDENCE/"ring-frequency-azimuth-revised.json"):
            if not holdout.is_file():continue
            for stage,raw in json.loads(holdout.read_bytes())["native_timings"].items():
                expected[holdout.name,stage]=raw["acquisition_id"],raw["cuda_event_elapsed_seconds"]
        for source in ("ring-directional-cuts.json.gz", "ring-junction.json.gz", "ring-arm.json.gz"):
            with gzip.open(EVIDENCE / source) as f:
                records = json.load(f)["records"]
            for record in records:
                for stage in record["stages"]:
                    raw = stage["performance"]
                    key = source, f"r{record['mesh']}-{stage['role']}"
                    expected[key] = raw["acquisition_id"], raw["cuda_event_elapsed_seconds"]
        with gzip.open(EVIDENCE / "ring-arm.json.gz") as f:
            for entry in json.load(f)["excluded"]:
                self.assertGreater(entry["telemetry_timeouts"],0)
                raw = entry["performance"]
                expected[("ring-arm.json.gz",entry["stage"])] = raw["acquisition_id"],raw["cuda_event_elapsed_seconds"]
        source = "bend-isolation.json.gz"
        with gzip.open(EVIDENCE / source) as f:
            study = json.load(f)
        for entry in study["excluded"]:
            raw = entry["performance"]
            expected[(source,entry["stage"])] = raw["acquisition_id"], raw["cuda_event_elapsed_seconds"]
        for record in study["records"]:
            for stage in record["stages"]:
                raw = stage["performance"]
                key = source, f"r{record['mesh']}-{stage['role']}"
                expected[key] = raw["acquisition_id"], raw["cuda_event_elapsed_seconds"]
        self.assertEqual(len(rows), len(expected))
        self.assertEqual(len({r["acquisition_id"] for r in rows}), len(expected))
        for row in rows:
            key = row["receipt"], row["stage"]
            self.assertEqual((row["acquisition_id"], float(row["cuda_event_elapsed_seconds"])), expected[key])
            self.assertEqual(int(row["cells"]), int(row["nx"]) * int(row["ny"]) * int(row["nz"]))

    def test_distributed_timing_tool_has_all_its_inputs(self):
        root = EVIDENCE.parents[1]
        catalog = json.loads((root / "docs/benchmarks.json").read_bytes())
        paths = (root / "packaging/source-files.txt").read_text().splitlines()
        self.assertEqual(paths,sorted(set(paths)))
        packaged = set(paths)
        packaged.update("docs/" + r[k] for r in catalog["entries"] for k in ("protocol", "result"))
        output = io.StringIO()
        export(EVIDENCE, output)
        needed = {"docs/verification/" + row["receipt"]
                  for row in csv.DictReader(io.StringIO(output.getvalue()))}
        # The public CSV preserves the original receipt name. Require each
        # distributed archive and compare its contents with the catalogue pin.
        from scripts.check_benchmark_manifest import PACKED
        import hashlib
        self.assertIn("scripts/check_benchmark_manifest.py", packaged)
        for name in needed:
            relative=name.removeprefix("docs/")+".gz"
            if relative in PACKED:
                self.assertIn(name+".gz",packaged)
                raw=gzip.decompress((root/(name+".gz")).read_bytes())
                self.assertEqual(hashlib.sha256(raw).hexdigest(),PACKED[relative])
            else:
                self.assertIn(name,packaged)
