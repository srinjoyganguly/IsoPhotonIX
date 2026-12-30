"""Six coating parameters and process comparisons under fixed declarations."""
import gzip
import json
import unittest

import numpy as np

from scripts import score_continuous_si30 as s

c = s.c


class ContinuousIndex(unittest.TestCase):
    def test_active_conditions(self):
        d = s.read()
        outcomes = d["outcomes"]
        self.assertEqual(len(outcomes),14)
        self.assertEqual(sum(v[0]==8 for v in outcomes),2)
        i = min((i for i in range(14) if outcomes[i][1]),key=lambda k:outcomes[k][-1])
        self.assertEqual(i,d["chosen"])
        x = np.array(d["solution"]["x"])
        self.assertEqual(x[-1],outcomes[i][-1])
        self.assertGreaterEqual(x[1],1.1)
        self.assertLessEqual(x[2],3.4)
        self.assertTrue(np.all(x[3:6]>=s.m.LOW))
        w = s.m.inputs()[1]
        values,jac = c.constraints(x,w)
        self.assertGreater(min(values),-1e-9)
        self.assertLess(abs(min(values[5:])),1e-9)
        # Exercise all inequality rows including the epigraph column.
        v = np.array([.6,-.3,.1,.2,-.7,.05,.9])
        step = 1e-6
        grad = (c.constraints(x+step*v,w)[0]-c.constraints(x-step*v,w)[0])/(2*step)
        np.testing.assert_allclose(jac@v,grad,rtol=2e-7,atol=2e-7)

    def test_derivatives_and_stress_corners(self):
        w = [1.48,1.61]
        for x in [*c.controls(),np.array([1.85,1.2,2.3,.08,.12,.09])]:
            err = s.audit(x,w)
            self.assertTrue(np.all(err<=[1e-11,1e-11,*[2e-6]*6,*[2e-7]*6]))

    def test_holdout_and_discordance(self):
        r = json.loads(gzip.decompress(c.PLAN.with_name("continuous-si30-validation.json.gz").read_bytes()))
        self.assertEqual(r["script"],s.m.sha(s.__file__))
        self.assertEqual(r["design"],s.PIN)
        self.assertFalse(set(s.FRESH)&set(c.old.FRESH))
        self.assertEqual(len(s.FRESH),128)
        winner,stress,nominal = r["rows"]
        self.assertTrue(np.all(np.asarray(winner["means"])<=s.m.LIMITS))
        self.assertFalse(r["passed"])
        for row in r["rows"]:
            self.assertTrue(row["valid"])
            for law,control in zip(row["laws"],winner["laws"]):
                self.assertEqual(law["joint"],control["joint"]+law["gain"]-law["loss"])
                self.assertLess(law["lower"],.98)
        for i,v in enumerate(winner["laws"]):
            # Every rejection in these paired draws includes the oblique TE channel.
            self.assertEqual(v["counts"][3],v["joint"])
            self.assertGreater(v["joint"],nominal["laws"][i]["joint"])
            self.assertLess(v["joint"],stress["laws"][i]["joint"])
