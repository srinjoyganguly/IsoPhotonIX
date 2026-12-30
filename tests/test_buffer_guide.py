"""Admission and synthetic data-shape controls. No simulation in this module."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scripts import buffer_guide as w


class LateralBuffer(unittest.TestCase):
    def test_registered_clocks_and_offline_only_reference(self):
        times = w.d.env.meep_volume_steps
        for r, c in w.inputs().items():
            self.assertEqual(c["steps"], 36*r)
            self.assertEqual(c["size"], [8,4.5,4])
            if r in w.NATIVE:
                self.assertEqual(times(r,60), c["steps"])
                self.assertGreaterEqual(w.NATIVE[r], (144*r**3/1024+1024)/.8)
            else:
                self.assertEqual(r, 44)
                self.assertEqual(times(r,60), c["steps"]-1)
                with self.assertRaises(ValueError):
                    w.acquire(44, "gpu")

    def test_signed_fields_axis_and_dark_output(self):
        r = 4
        dims = (32,18,16)
        with TemporaryDirectory() as name:
            path = Path(name)
            for k,n in zip("xyz",dims):
                np.save(path/k, (np.arange(n)+.5)/r-n/(2*r))
            for k in w.d.native.keys[3:]:
                np.save(path/k, np.full(dims,-1.))
            self.assertEqual(w.inspect(path,r)["downstream"],1.)
            np.save(path/"Ey", np.zeros(dims))
            with self.assertRaisesRegex(ValueError,"Dark"):
                w.inspect(path,r)
            np.save(path/"Ey", np.ones(dims, dtype=np.float32))
            with self.assertRaisesRegex(ValueError,"Wrong Ey"):
                w.inspect(path,r)
            np.save(path/"Ey", np.ones(dims))
            np.save(path/"y", (np.arange(18)-9)/r)
            with self.assertRaises(AssertionError):
                w.inspect(path,r)
