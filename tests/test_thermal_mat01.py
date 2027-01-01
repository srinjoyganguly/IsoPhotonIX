import gzip
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np
from scripts import thermal_mat01 as m


class ThermalReadout(unittest.TestCase):
    def test_occlusion(self):
        x = np.array([0, 1, 6, 12, 13])
        values, mask = m.observe(x, x, x+1, [0, 1, 6, 12, 14])
        self.assertEqual(mask, "ogXX")
        self.assertEqual(values[0], 3.)
        self.assertTrue(np.isnan(values[1:]).all())

    def test_affine_invariance(self):
        short, long = [m.predictions(p, .18, 1) for p in m.PERIODS]
        observed = 1+.62*(long-1)
        np.testing.assert_allclose(m.contrast(short), m.contrast(observed), atol=1e-14)
        self.assertTrue(np.isnan(m.contrast(short)[5]))
        good = m.scale_bounds(observed, short)
        self.assertTrue(good["possible"] and good["lo"] < .62 < good["hi"])
        self.assertFalse(m.scale_bounds(observed, short**2)["possible"])
        with self.assertRaises(ArithmeticError):
            m.contrast(np.ones_like(observed))

    def test_registered_comparisons(self):
        r = json.loads(gzip.decompress((m.DOC/"thermal-mat01.json.gz").read_bytes()))
        self.assertEqual(sha256(Path(m.__file__).read_bytes()).hexdigest(), r["script"])
        self.assertTrue(r["valid"])
        for name in ("main", "alternate"):
            self.assertGreater(r[name]["scaling"]["maximum"], .05)
            self.assertLess(r[name]["contrast"]["maximum"], .05)
            for record in r[name]["periods"]:
                self.assertEqual([v["possible"] for v in record["scale"]], [True, False]*2)
        self.assertGreater(r["earlier"][1]["interval"][0], .1165)
