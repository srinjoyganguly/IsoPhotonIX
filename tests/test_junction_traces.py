"""Independent synthetic fields and all-window checks on the public audit."""
import gzip
import json
import unittest

import numpy as np

from scripts import check_junction_traces as audit


class JunctionTraces(unittest.TestCase):
    def test_interference_is_signed_and_nonzero(self):
        base = np.array([2, 0, 0, 1], complex)[:, None, None]
        delta = np.array([1 + 1j, 0, 0, 2 - 1j])[:, None, None]
        for sign in (1, -1):
            flip_h = np.array([1, 1, sign, sign])[:, None, None]
            terms = audit.decompose(flip_h * base, flip_h * (base + delta), 1)
            np.testing.assert_allclose(terms, sign * np.array([3., .5, 2.5]))

    def test_mixed_trace_both_directions(self):
        # Unit phasor flux from the -Ez Hu term.
        mode = np.array([0., 2., -1., 0.])[:, None, None]
        signals = np.stack([mode, mode * np.array([1, 1, -1, -1])[:, None, None]])
        channels = audit.project(signals, mode, 1)
        np.testing.assert_allclose(channels, np.eye(2))
        signed = audit.product(signals, signals, 1)
        masks = np.array([[True, False], [True, True]])
        for outgoing in (0, 1):
            got = audit.trace(signed, channels, masks, outgoing)
            np.testing.assert_allclose(got, [[outgoing] * 3, [.5, .5, 1.]])
            np.testing.assert_allclose(audit.share(channels, outgoing), [outgoing, 1 - outgoing])
        with self.assertRaises(ValueError):
            audit.trace(signed, channels, ~masks, 0)
        with self.assertRaises(ValueError):
            audit.share(channels * 0, 0)

    def test_audit_preserves_parent_cases_including_ineligible(self):
        parent = audit.bound(audit.DOC / "ring-junction.json.gz", audit.PARENT)
        report = json.loads(gzip.decompress((audit.DOC / "ring-junction-traces.json.gz").read_bytes()))
        self.assertEqual(report["implementation_sha256"], audit.digest(audit.__file__))
        self.assertEqual(report["parent_sha256"], audit.PARENT)
        self.assertEqual(report["parent_full_sha256"], parent["full_precision_sha256"])
        self.assertEqual(report["windows_halfwidth_offset_um_c"], parent["original_then_short_halfwidth_offset_um_c"])
        original = {(r["mesh"], p["launch"], p["angle_deg"]): p
                    for r in parent["records"] for p in r["passages"]}
        for row in report["cases"]:
            p = original.pop((row["mesh"], row["launch"], row["angle_deg"]))
            for key in ("isolated", "opposite_isolated", "centre_clear", "flanks_clear"):
                self.assertEqual(row[key], [item[key] for item in p["packets"]])
            self.assertEqual(np.shape(row["time"]), (18, 3))
            if row["angle_deg"] in (0, 180):
                self.assertEqual(np.shape(row["arm_time"]), (18, 3))
            for band, prior in zip(row["bands"], p["bands"], strict=True):
                windows = prior["windows"]
                for key in ("joint_pass", "eligible"):
                    self.assertEqual(band[key], [w[key] for w in windows])
                self.assertEqual(len(band["incoming"]), 18)
                if row["launch"] == "+x":
                    self.assertEqual(band["loaded_numerical_pass"], [w["loaded"]["numerical_pass"] for w in windows])
                    change, power, cross, ccw, cw = np.transpose(band["difference"])
                    self.assertTrue(np.all((ccw >= 0) & (cw >= 0)))
                    self.assertTrue(np.all(abs(change - power - cross) <= 2e-6 * (abs(power) + abs(cross))))
                else:
                    self.assertNotIn("difference", band)
        self.assertFalse(original)
