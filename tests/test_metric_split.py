"""Longitudinal redistribution, registration and signed acceptance checks."""
from decimal import Decimal, localcontext
import gzip
import math
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import metric_split as split, review_metric_split as review
from scripts.split_taper.scripts import metric_physical_study as registry


class SplitGrid(unittest.TestCase):
    def test_same_outer_edges_and_rounding_from_integrated_error(self):
        x = np.linspace(-50, -12, 951)
        y = split.refine(x)
        start = 25
        length = 36*(40**2-35**2)/(40**2-30**2)
        end = np.argmin(abs(x-(-49+length)))
        np.testing.assert_array_equal(y[:start+1], x[:start+1])
        np.testing.assert_array_equal(y[-(len(x)-end):], x[end:])
        self.assertAlmostEqual(np.median(np.diff(y[start:start+600])), .030, places=4)
        self.assertLess(max(abs(np.diff(np.log(np.diff(y))))), np.log(1.15))
        self.assertGreater(len(y), len(split.control.refine(x)))
        with self.assertRaises(ValueError):
            split.refine(x[::2])

    def test_only_one_trial_dispatches(self):
        self.assertIs(registry.module("taper-split"), split)
        self.assertEqual(registry.arguments(split.STUDY), ["--etch-z", split.STUDY])
        for k in (split.control.STUDY, None):
            with self.assertRaises(ValueError):
                registry.module(k)
        with self.assertRaises(ValueError):
            registry.mesh_x([], {}, 30, split.STUDY)
        x = np.arange(4.)
        self.assertIs(registry.mesh_x(x, {}, 40, split.STUDY), x)

    def setUp(self):
        data = json.loads(gzip.decompress(split.PROTOCOL.with_name("finite-fiber-axial35.json.gz").read_bytes()))
        self.before = data["held_out"]
        self.c = review.check.compare(self.before, self.before, self.before["power"], [0.]*5)

    def score(self):
        return review.assess(self.before, self.before, self.c)

    def test_missing_contrast_and_above_floor_phase(self):
        self.assertTrue(self.score()["all_five"])
        req = self.score()["return_phase_required"]
        self.assertEqual(req, [True]*4+[False])
        r = self.c["direct"]["weak_return"]
        r["phase_available"][1] = False
        self.assertFalse(self.score()["together"][1])
        r["phase_available"][4] = True
        with self.assertRaises(ValueError):
            self.score()

    def test_unaltered_raw_decisions(self):
        self.c["common_20nm"]["phase_delta_rad"][2] = -.100001
        self.c["direct"]["power_delta_pp"][4] = 1.000001
        self.c["direct"]["prediction"]["residual_rad"][1] = None
        self.c["direct"]["weak_return"]["amplitude_available"][0] = False
        self.assertEqual(self.score()["together"], [False,False,False,True,False])
        self.c["direct"]["power_pass"] = [True] * 4
        with self.assertRaises(ValueError):
            self.score()

    def test_pins_and_complex_inconsistency(self):
        self.assertEqual(review.sha(split.FORECAST), review.job.FORECAST)
        pred = json.loads(split.FORECAST.read_bytes())
        self.assertEqual(pred["protocol"], review.sha(split.PROTOCOL))
        self.assertEqual(pred["code"], review.sha(Path(split.__file__)))
        self.assertLess(max(abs(np.array(pred["split_minus_35"]))), .05)
        self.c["direct"]["complex_return_delta_magnitude"][4] = .00001
        with self.assertRaises(AssertionError):
            self.score()

class SplitMeasurement(unittest.TestCase):
    def test_signed_comparisons_and_device_ledger(self):
        path=split.PROTOCOL.with_name("finite-fiber-split.json.gz")
        data=json.loads(gzip.decompress(path.read_bytes()))
        self.assertEqual(data["plan"],review.sha(split.PROTOCOL))
        self.assertEqual(data["code"],review.sha(Path(review.__file__)))
        self.assertEqual(data["replay"],review.sha(path.with_name("finite-fiber-axial35.json.gz")))
        uniform=json.loads(gzip.decompress(path.with_name("finite-fiber-axial35.json.gz").read_bytes()))
        computed = review.assess(uniform["held_out"], data["split"], data["from35"])
        # BLAS norm reductions can differ by one rounding unit. Check the recorded
        # diagnostic independently and compare every decision bit exactly.
        a = uniform["held_out"]["spectrum"]["s11"]
        b = data["split"]["spectrum"]["s11"]
        with localcontext() as ctx:
            ctx.prec = 80
            total = sum((Decimal(x)-Decimal(y))**2 for key in ("real", "imag")
                        for x,y in zip(a[key], b[key], strict=True))
            rms = float((total / 5).sqrt())
        self.assertLessEqual(abs(computed["unchanged35_rms"] - rms), math.ulp(rms))
        self.assertEqual(data["decision"], dict(computed, unchanged35_rms=rms))
        self.assertTrue(data["decision"]["all_five"])
        self.assertEqual(data["decision"]["return_phase_required"],[True]*4+[False])
        for k in ("from40","to30"):
            self.assertEqual(data[k]["direct"]["phase_pass"],[False]*5)
        self.assertEqual(data["split"]["vendor"]["nominal"],[False]+[True]*4)
        self.assertEqual(data["split"]["vendor"]["throughout"],[False,True,False,True,True])
        self.assertFalse(data["reflection"]["supported"])
        self.assertEqual(data["reflection"]["methods"]["two_pass"]["passed"],[True,False,True,True,True])
        self.assertEqual(data["reflection"]["methods"]["one_way"]["passed"],[True]*5)
        for role,count,windows in (("reference",16667,3),("device",70000,19)):
            c=data["clocks"][role]
            self.assertEqual((c["cells"],c["device"],c["steps"],c["dt_seconds"],len(c["windows"])),
                             (22666500,"cuda:0",count,3.6e-17,windows))
            self.assertTrue(c["duration_qualified"] and c["cuda_event_seconds"]>0)

    def test_cross_calibration_does_not_qualify_either_return_law(self):
        from scripts.cross_taper_returns import evaluate
        rows=evaluate()
        self.assertEqual(len(rows),5)
        self.assertNotIn(("35","split"),rows)
        self.assertTrue(all(t[2]["rms"]<t[1]["rms"] for t in rows.values()))
        for n,count in ((1,36),(2,47)):
            self.assertEqual(sum(t[n]["passed"] for t in rows.values()),count)
            self.assertTrue(all(1<=t[n]["factor"]<=3.17 for t in rows.values()))

    def test_return_sensitivity(self):
        from scripts.cross_taper_returns import phase_checks
        rows = list(phase_checks())
        self.assertEqual(len(rows), 20)
        for n,i,j,k,err,lo,hi,circle in rows:
            self.assertEqual(err.shape, (3,5))
            self.assertTrue(np.all((lo <= err) & (err <= hi)))
            self.assertTrue(np.all(circle <= err[0]))
            self.assertTrue(np.all((lo > .005) | (hi <= .005)))
            if (n,i,j,k) == (2,"40","30","split"):
                self.assertAlmostEqual(lo[1], .005080845, places=9)
            if (n,i,j,k) == (2,"30","split","40"):
                self.assertAlmostEqual(circle[1], .005768283, places=9)
