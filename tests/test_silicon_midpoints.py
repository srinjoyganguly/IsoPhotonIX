"""Check source separation and the sensitivity of the transfer forecasts."""
import gzip
from itertools import product
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import forecast_silicon_midpoints as plan
from scripts import score_silicon_midpoints as audit


class Midpoints(unittest.TestCase):
    def test_corner_bounds_against_separate_refits(self):
        train = np.arange(740,781,10)
        test = train[:-1]+5
        k = np.linspace(.008,.006,len(train))
        u = np.linspace(.04,.09,len(train))
        forecast = plan.envelope(train,k,u,test)
        fits = [plan.wang.absorption_models(train,k*(1+u*signs),test)
                for signs in product((-1,1),repeat=len(train))]
        for key,series in forecast["models"].items():
            values = np.array([fit[key] for fit in fits])
            for name,op in (("low",np.min),("high",np.max)):
                np.testing.assert_allclose(series[name],op(values,axis=0),rtol=0,atol=1e-15)
        with self.assertRaises(ValueError):
            plan.envelope(train,k,u,train[1:-1])

    def test_modified_input_withholds_forecasts(self):
        with self.assertRaisesRegex(ValueError,"Forecast"):
            audit.assess(plan.PLAN,plan.PLAN)
        with self.assertRaisesRegex(ValueError,"absorption data"):
            audit.assess(plan.PLAN,plan.DOC/"silicon-midpoints-forecast.json.gz")

    def test_registered_results(self):
        def read(name):
            return json.loads(gzip.decompress((plan.DOC/name).read_bytes()))
        fixed = read("silicon-midpoints-forecast.json.gz")
        report = read("silicon-midpoints.json.gz")
        self.assertEqual(report["forecast"],audit.FROZEN)
        self.assertEqual(report["protocol"],plan.digest(plan.PLAN))
        self.assertEqual(report["reducer"],plan.digest(Path(audit.__file__)))
        self.assertEqual(fixed["nm"],list(range(745,836,10)))
        for key,last in (("single_wafer",830),("wafer_change",840)):
            arm = fixed[key]
            self.assertEqual(arm["training_nm"],list(range(740,last+1,10)))
            self.assertEqual(arm["target_nm"],report[key]["nm"])
            self.assertFalse(set(arm["training_nm"])&set(fixed["nm"]))
        expected = dict(wang_root_absorption=(9,4),wang_linear_k=(9,3),green_linear=(9,3),
                        green_fixed=(9,4),green_refined=(9,4),jellison_refined=(4,0))
        for key,counts in expected.items():
            row = report["single_wafer"]["models"][key]
            self.assertEqual((row["joint"],row["throughout"]),counts)
            self.assertEqual(report["wafer_change"]["models"][key]["joint"],int(key!="jellison_refined"))
            if key.startswith("wang"):
                self.assertFalse(any(map(all,row["training_and_target_endpoints"])))
            if key.startswith("green_") and key!="green_linear":
                fitted = fixed["forecasts"][key]["fit"]
                self.assertTrue(fitted["qualified"])
                self.assertFalse(set(fitted["trained_nm"])&set(fixed["nm"]))
