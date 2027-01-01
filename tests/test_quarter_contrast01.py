"""Recompute ring contrasts and distinguish partial evidence from full recovery."""
import gzip
import json
from pathlib import Path
import unittest


def receipt(name):
    path = Path(__file__).resolve().parents[1]/"docs/verification"/("ring-"+name+".json.gz")
    return json.loads(gzip.decompress(path.read_bytes()))


class QuarterContrast(unittest.TestCase):
    def test_same_device_different_mesh(self):
        x = receipt("quarter01")
        a, b = (x["meshes"][k] for k in ("24","28"))
        contrast = x["r28_minus_r24"]["quarter"]
        self.assertFalse(x["quarter_strict_pass"])
        self.assertTrue(x["central_time_pass"] and x["straight_pass"])
        for row in a,b:
            s = row["quarter"]
            self.assertEqual(s["independent"]["complex_entries"], 4*3*x["bins"])
            for peak, direct in zip(s["peaks"], s["independent"]["peak_um"], strict=True):
                self.assertAlmostEqual(peak["wavelength_um"],direct,12)
            self.assertEqual(row["audit"]["restart"]["resumed_at_sample"],0)
            self.assertTrue(row["audit"]["admissible"])
            self.assertFalse(s["vendor"]["peak_pass"])
            self.assertTrue(s["peaks"][1]["qualified"])
        self.assertFalse(a["quarter"]["peaks"][0]["qualified"])
        p,q = [r["quarter"]["peaks"][1] for r in (a,b)]
        self.assertAlmostEqual(1000*(q["wavelength_um"]-p["wavelength_um"]),contrast["central_shift_nm"])
        self.assertAlmostEqual(q["drop_power"]-p["drop_power"],contrast["central_height_change"])
        self.assertGreater(abs(contrast["central_shift_nm"]),.30)
        self.assertGreater(abs(contrast["central_height_change"]),.02)
        for name in x["channels"]:
            for metric in ("power","phase"):
                tally=contrast["channels"][name][metric]
                self.assertEqual(tally["eligible"]+tally["excluded"],x["bins"])
                self.assertLess(tally["within_limit"],tally["eligible"])

    def test_interrupted_prefix(self):
        row = receipt("quarter01-prefix")
        self.assertTrue(row["observed_arrays_match"])
        self.assertFalse(row["full_recovery_trial_pass"])
        self.assertEqual(sorted(v["count"] for v in row["fields"].values()),[4,4,4,23,23])
        self.assertFalse(any(v["mismatched"] for v in row["fields"].values()))

    def test_fresh_process_matches_the_entire_native_series(self):
        result = receipt("quarter01-cold")
        t = result["trial"]
        a, b = t["pause"], t["timing"]["plus-half"]
        self.assertEqual(a["step"], 55296)
        self.assertEqual(t["restart"]["resumed_at_sample"]*9, a["step"])
        self.assertEqual(b["steps"], 156753)
        self.assertNotEqual(a["id"], b["acquisition_id"])
        self.assertEqual(len(set(result["identities"]+result["confirmation"])), 11)
        fields = result["fields"]
        self.assertEqual(fields["plus-half"]["original"]["projections"][1], [17417,4,5,2])
        self.assertEqual(fields["last_state"]["count"], 4)
        self.assertEqual(sum(row["count"] for row in fields.values()), 106)
        for row in fields.values():
            self.assertEqual(row["mismatched"], [])
            self.assertEqual(len(row["original"]), row["count"])
        self.assertTrue(result["pilot_match"] and result["full_recovery_trial_pass"])
