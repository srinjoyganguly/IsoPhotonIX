import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from backend.ring_refinement_evidence import measured_ring_catalog


ROOT=Path(__file__).resolve().parents[1]


class RingRefinementCatalogTest(unittest.TestCase):
    def test_measured_rows_are_traceable_and_preserve_negative_results(self):
        data=measured_ring_catalog(ROOT)
        by_id={r["id"]:r for r in data["rows"]}
        self.assertTrue(by_id["r20"]["structural_gate"])
        self.assertFalse(by_id["r24"]["structural_gate"])
        self.assertFalse(by_id["r24"]["peaks"][0]["stable"])
        for row in by_id.values():
            tail=row["source_url"].split("/blob/")[-1]
            commit,path=tail.split("/",1)
            self.assertRegex(commit,"^[a-f0-9]{40}$")
            raw=ROOT/path
            if raw.is_file():
                self.assertEqual(hashlib.sha256(raw.read_bytes()).hexdigest(),row["source_sha256"])
                native=json.loads(raw.read_bytes())
                self.assertEqual(row["clock"]["steps"],native["native_timings"]["plus-half"]["steps"])
            self.assertAlmostEqual(row["central_error_nm"],row["peaks"][1]["wavelength_nm"]-data["lumerical"]["wavelength_nm"])

    def test_altered_local_measurements_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);d=root/"docs/verification";d.mkdir(parents=True)
            (d/"ring-workbench-measurements.json").write_text('{"schema":1,"rows":[{}]}')
            with self.assertRaisesRegex(ValueError,"verified receipt"):
                measured_ring_catalog(root)
