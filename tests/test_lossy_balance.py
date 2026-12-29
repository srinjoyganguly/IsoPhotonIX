"""Signed discrete-power replay and analytical controls."""
import gzip
import json
import unittest

import numpy as np

from scripts import check_lossy_balance as balance


class PowerBalanceTests(unittest.TestCase):
    def test_uniform_attenuating_wave(self):
        r = 10
        index = 1.8+.001j
        e = np.zeros((3, 3*r, 3*r), dtype=complex)
        h = np.zeros_like(e)
        e[1], h[2] = 1, index
        got = balance.terms(e, h, np.full_like(e, index**2), r)
        self.assertEqual(got["stretch_yz"], [0., 0.])
        self.assertAlmostEqual(got["material"], 2*balance.K0*index.imag)
        with self.assertRaises(ValueError):
            balance.terms(e, -h, np.full_like(e, index**2), r)

    def test_six_native_archives(self):
        with gzip.open(balance.RULE.with_name("vector-lossy-balance.json.gz")) as stream:
            result = json.load(stream)
        self.assertEqual(result["source_sha256"], balance.digest(balance.RULE.parents[2]/"scripts/check_lossy_balance.py"))
        self.assertEqual(result["protocol_sha256"], balance.digest(balance.RULE))
        self.assertEqual([c["res"] for c in result["cases"]], [40, 56, 80])
        for c in result["cases"]:
            self.assertTrue(c["identity"] and c["material_check"]["passed"])
            off, on = c["stages"]
            self.assertEqual(off["material"], 0)
            self.assertGreater(on["material"], 0)
            self.assertLess(max(off["stretch_yz"]), 0)
            self.assertAlmostEqual(on["index_rate"]-off["index_rate"], c["increment"])
            for row in c["stages"]:
                self.assertTrue(row["balance_pass"])
                self.assertLessEqual(max(map(abs, row["periodic_yz"])), 1e-11)
                self.assertAlmostEqual(sum(row["stretch_yz"])+row["material"], row["index_rate"], delta=1e-10)
