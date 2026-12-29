"""Held-out absorption predictions and measurement limits."""
import gzip
import json
import unittest

import numpy as np

from scripts.check_silicon_transfer import DOC, PROTOCOL, TRANSCRIPT, absorption_models, digest, score


class SiliconTransfer(unittest.TestCase):
    def test_exact_indirect_law(self):
        wave = np.arange(740, 841, 10)
        k = wave * 1e-7 * (100000/wave - 100)**2 / (4*np.pi)
        result = absorption_models(wave[::2], k[::2], wave[1::2])
        np.testing.assert_allclose(result["root_absorption"], k[1::2], rtol=1e-13)
        np.testing.assert_allclose(result["linear_k"], (k[:-1:2]+k[2::2])/2)
        for bad in ([740], [770, 800], [850]):
            with self.assertRaises(ValueError):
                absorption_models(wave[::2], k[::2], np.array(bad))

    def test_relative_absolute_and_uncertainty_are_distinct(self):
        result = score([.001, .01, .005], [.0013, .0106, .0054], [.05]*3)
        self.assertEqual(result["central_absolute_relative"], [[True, False], [False, True], [True, True]])
        self.assertEqual((result["joint"], result["throughout"]), (1, 0))
        for invalid in ([], [np.nan], [-1], [.0001]):
            with self.assertRaises(ValueError):
                score(invalid, [.005], [.05])

    def test_fixed_transfer_failures_and_distinct_specimens(self):
        rec = json.loads(gzip.decompress((DOC/"silicon-transfer-295.json.gz").read_bytes()))
        self.assertEqual(rec["transcript"], TRANSCRIPT)
        self.assertEqual(rec["protocol"], digest(PROTOCOL))
        for key, size, expected in [("silicon-295K.json", 5, (5, 4)),
                                    ("jellison-room-temperature.json", 11, (4, 1))]:
            row = rec["transfer"][key]
            self.assertEqual(len(row["nm"]), size)
            self.assertEqual(tuple(row["scores"][k] for k in ("joint","throughout")), expected)
        self.assertFalse(rec["transfer"]["jellison-room-temperature.json"]["fit"]["qualified"])
        self.assertEqual(rec["registered_mixed_wafers"]["test_nm"], [750, 770, 790, 810, 830])
        self.assertEqual(rec["posthoc_one_wafer"]["train_nm"][-1], 820)
