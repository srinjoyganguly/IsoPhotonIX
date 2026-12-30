"""Signed multi-line and flux interpretations have independent failure gates."""
import gzip
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import review_flux_si30 as f

p = f.p


class MultiRing(unittest.TestCase):
    def test_two_lines_with_signed_rates_and_a_node(self):
        t = np.arange(801)/8
        a = np.exp(-.001*t)*np.cos(2*np.pi*.637*t+.3)
        b = np.exp(.002*t)*np.sin(2*np.pi*.663*t-.7)
        y = np.column_stack([a+.2*b,a-.2*b,.01*b])
        expected = [[.637,.002],[.663,-.004]]
        poles,_,_ = p.pencil(y,.125)
        np.testing.assert_allclose(poles,expected,atol=1e-11,rtol=0)
        self.assertIsNone(next(p.pencil(y[:,:1]*0+a[:,None],.125)))
        if find_spec("scipy"):
            u,v,*_ = p.fit(t,y)
            for method in (u,v):
                np.testing.assert_allclose(method,expected,atol=1e-11,rtol=0)
        with self.assertRaises(ValueError):
            p.fit(t,np.zeros_like(y))

    def test_signed_energy_and_endpoint_flux(self):
        a = np.zeros((1283,13))
        a[:,0] = np.arange(len(a))/8
        a[:,4] = np.exp(-.002*a[:,0])
        a[:,5:] = .002*a[:,4,None]*[.4,.4,.1,.1,0,0,.3,.3]
        record = f.integrate(a,20)
        self.assertTrue(record["passed"])
        self.assertAlmostEqual(record["total"],.002,13)
        self.assertAlmostEqual(record["aperture"],.0012,13)
        a[:,5] *= -1
        self.assertFalse(f.integrate(a,20)["passed"])
        a[:,5] *= -1
        a[::2,5:11] *= 1.2
        a[1::2,5:11] *= .8
        coarse = f.integrate(a,60)
        self.assertLess(coarse["errors"][0],1e-5)
        self.assertGreater(coarse["errors"][3],.05)
        self.assertFalse(coarse["passed"])

    def test_registered_failures(self):
        d = json.loads(gzip.decompress(p.PLAN.with_name("poles-si30.json.gz").read_bytes()))
        self.assertEqual(d["script"],p.sha(p.__file__))
        self.assertEqual(d["protocol"],p.sha(p.PLAN))
        self.assertEqual(json.loads(p.PLAN.read_bytes())["parent"],p.sha(p.prior.OUT))
        self.assertEqual(d["counts"],dict(frequency=48,shift=48,positive=48,rate=0,excess=0))
        self.assertFalse(d["passed"])
        for j,row in enumerate(d["stages"]):
            self.assertTrue(row["passed"])
            self.assertLess(np.max(row["errors"]),.05)
            if j%2==0:
                self.assertLess(max(row["parity_max"]),.05)
            lo,hi = np.asarray(row["limits"])[:,0]
            self.assertTrue(np.all((hi-lo)/lo<=[.002,.05]))

    @unittest.skipUnless(find_spec("scipy"),"SciPy for nonlinear refits")
    def test_sensitivity_scale(self):
        from scripts import condition_si30 as c

        t = np.arange(1283)/8
        a = np.exp(-.001*t)*np.cos(2*np.pi*.637*t)
        b = np.exp(-.003*t)*np.sin(2*np.pi*.663*t)
        y = np.c_[a+.2*b,a-.2*b,b]
        noise = np.random.default_rng(455).standard_normal(y.shape)
        first,twice = [c.check(np.c_[t,y+z*noise]) for z in (1e-6,2e-6)]
        self.assertTrue(first[5] and twice[5])
        self.assertFalse(twice[6])
        self.assertAlmostEqual(first[0],.002,7)
        self.assertAlmostEqual(twice[2]/first[2],2,5)
