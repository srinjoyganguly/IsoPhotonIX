import gzip
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import taper_window01 as win


class Window(unittest.TestCase):
    def test_signed_components(self):
        n = np.ones(5,dtype=complex)
        z = {"40":n,"30":-n,"trial":1j*n}
        # Calibration predicts prompt 1 and late i, same on all five channels.
        h = {"40":np.array([n,2*n]).T,"30":np.array([n,0*n]).T,
             "trial":np.array([1.1*n,(1.1+1.4j)*n]).T}
        out = win.parts(h,z,0)
        np.testing.assert_allclose(out["first"],[[.1,0]]*5)
        np.testing.assert_allclose(out["last"],[[0,.4]]*5)
        np.testing.assert_allclose(out["fraction_late"],16/17)
        np.testing.assert_allclose(out["amplitude_only_error"],0,atol=1e-12)
        np.testing.assert_allclose(out["phase_only_error"],.4)
        with self.assertRaisesRegex(ValueError,"calibration"):
            win.parts(h,dict(z,**{"30":n}),0)

    def test_recorded_errors_include_the_miss(self):
        raw = win.PLAN.with_suffix(".json.gz").read_bytes()
        report = json.loads(gzip.decompress(raw))
        self.assertEqual(report["code"],win.echo.digest(Path(win.__file__)))
        self.assertEqual(report["plan"],hashlib.sha256(win.PLAN.read_bytes()).hexdigest())
        self.assertFalse(report["late_1525"])
        for k in ("35","split"):
            r = report["cases"][k]
            for row in r["variants"].values():
                self.assertEqual(row["passed"],[e<=.005 for e in row["error"]])
                self.assertEqual(row["passed"],[True,k=="35",True,True,True])
            for w in r["windows"]:
                total = np.add(w["first"],w["last"])
                np.testing.assert_allclose(total,w["total"],atol=1e-12,rtol=0)
                lengths = np.linalg.norm(total,axis=1)
                np.testing.assert_allclose(lengths,r["variants"]["phase"]["error"],atol=1e-12,rtol=0)
                fractions = (total*w["last"]).sum(axis=1)/lengths**2
                np.testing.assert_allclose(fractions,w["fraction_late"],rtol=0,atol=1e-12)
                if k=="split":
                    self.assertTrue(.357 < fractions[1] < .381)
