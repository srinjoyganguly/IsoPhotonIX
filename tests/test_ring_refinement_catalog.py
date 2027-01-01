import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from backend.dataset_catalog import required_report_bytes
from backend.ring_refinement_evidence import measured_ring_catalog, measured_ring_spectrum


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


class RingSpectrumTests(unittest.TestCase):
    def test_phase_explanation_retains_the_failed_arc_limits(self):
        model=measured_ring_catalog(ROOT)["phase_mechanisms"]
        self.assertEqual((model["clipped_window_count"],model["window_count"]),(2,9))
        self.assertGreater(model["peak_edge_fraction"],model["edge_limit"])
        for filename,identity in model["source_sha256"].items():
            source=ROOT/"docs/verification"/filename
            self.assertEqual(hashlib.sha256(required_report_bytes(source)).hexdigest(),identity)
        fine=model["contrasts"][1]
        self.assertAlmostEqual(fine["observed_nm"],-5.3,8)
        self.assertAlmostEqual(fine["straight_nm"],-9.40824,4)
        self.assertTrue(all(v<-8.8 for v in fine["ideal_bend_nm"]))
        self.assertTrue(all(-5.09<v<-5.08 for v in fine["first_pass_nm"]["bottom-top"]))
        self.assertGreater(fine["quarter_difference_nm"],model["quarter_limit_nm"])
        self.assertFalse(fine["uniform_cause"])

    def test_original_masks_and_exact_filed_samples(self):
        current=measured_ring_catalog(ROOT)
        spectra=measured_ring_spectrum(ROOT,"drop","power")
        i=spectra["wavelength_nm"].index(current["lumerical"]["wavelength_nm"])
        for curve,row in zip(spectra["runs"],current["rows"],strict=True):
            self.assertEqual(len(curve["values"]),1003)
            self.assertEqual(curve["steps"],row["clock"]["steps"])
            self.assertAlmostEqual(curve["values"][i],row["vendor_selected_bin_native_power"][2],14)
            self.assertEqual(curve["accepted"],sum(x is not None for x in curve["values"]))
        phase=measured_ring_spectrum(ROOT,"reflection","phase")
        self.assertEqual([row["accepted"] for row in phase["runs"]],[125,24,76,105])
        self.assertIsNone(phase["runs"][-1]["values"][i])

    def test_unknown_quantity_and_changed_fields_are_refused(self):
        with self.assertRaises(ValueError):
            measured_ring_spectrum(ROOT,"drop","phase-unmasked")
        with tempfile.TemporaryDirectory() as out:
            root=Path(out);d=root/"docs/verification";d.mkdir(parents=True)
            (d/"ring-workbench-measurements.json").write_bytes((ROOT/"docs/verification/ring-workbench-measurements.json").read_bytes())
            (d/"ring-plotted-spectra.json.gz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"measured data"):
                measured_ring_spectrum(root,"through","power")
