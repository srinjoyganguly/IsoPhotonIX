import gzip
import json
import unittest

import numpy as np

from scripts import score_temperature_mat01 as s, score_stagger_mat01 as y


class ThermalFilm(unittest.TestCase):
    def test_controls(self):
        x = np.arange(5.)[:,None]*1e-3
        self.assertEqual(s.slopes(x,x+.05,1e-5)[0], 4)
        self.assertEqual(s.slopes(x,-x,1e-5)[0], 0)
        d = json.load(gzip.open(s.t.PLAN.with_name("temperature-mat01.json.gz")))
        self.assertEqual(s.f.sha(s.__file__), d["code"])
        self.assertEqual([m["joint_count"] for m in d["checks"].values()], [41,60,60,60])
        self.assertEqual([q[0] for q in d["checks"]["blend"]["secants"]], [20,0,15])
        self.assertEqual(d["joint"], [3,2,98,0,0])

    def test_homogeneous_substrate(self):
        x = np.array([.81])
        model = dict(epsilon_inf=s.t.NS**2, poles=[dict(delta_epsilon=0, resonance_per_um=2,
                                                      gamma_per_um=.01)])
        r = 250
        field = y.discrete(x,[model],r,[0,0,1,1])
        self.assertTrue(np.isfinite(field).all())
        self.assertEqual(field.shape,(1,1,2))
        u = 2*np.sin(np.pi/(2*x*r))
        a,b = 2*np.arcsin(u),2*np.arcsin(s.t.NS*u)
        rho = (np.exp(1j*a)-np.exp(1j*b))/(np.exp(1j*b)-np.exp(-1j*a))
        exact = np.stack([rho*np.exp(2j*a*r),(1+rho)*np.exp(1j*(a+b)*r)],axis=-1)
        np.testing.assert_allclose(field[0],exact,rtol=0,atol=1e-12)

    def test_profile(self):
        d = json.load(gzip.open(s.t.PLAN.with_name("stagger-mat01.json.gz")))
        self.assertEqual(s.f.sha(y.__file__), d["code"])
        self.assertEqual([y.CASES[i] for i in d["profiles"]], [(.5,1,.5,1)])
        for tag in ("coarse","fine"):
            self.assertLess(max(q[0] for q in d[tag]["discrete"][1:]), 1e-7)
            self.assertLess(d[tag]["discrete"][0][21], 1e-7)
        self.assertEqual(np.sum(d["joint"][1:]), 2099)
        self.assertEqual([v[0] for v in d["slopes"]], [12,80,80,80])
        self.assertTrue(np.all(np.greater(d["minimum_span"], [2e-5,2e-6,2e-5])))
