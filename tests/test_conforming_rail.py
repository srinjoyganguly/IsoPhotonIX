import unittest

import numpy as np

from scripts.propagate_rail import geometry
from scripts.split_rail import geometry as split
from scripts.review_conforming_rail import cases, check, phases, reference


class Conforming(unittest.TestCase):
    def test_analytic_pec_and_bad_field(self):
        a = cases()[1]["b"][0]
        y, z, eps = geometry(*a[:4])
        m, n = eps.shape
        ey = np.tile(np.sin(np.pi*z[1:-1]/z[-1]), (m,1))
        e = np.r_[np.zeros((m-1)*(n-1)), ey.ravel(), np.zeros((m-1)*n)]
        data = dict(y=y,z=z,E=e)
        f = np.hypot(a[-1], np.sin(np.pi/(2*n))*n/(np.pi*z[-1]))/3.48
        self.assertTrue(check(data,a,f)["passed"])
        e[20] += .01
        self.assertFalse(check(data,a,f)["passed"])

    def test_interfaces_and_holdout(self):
        y,z,eps = geometry(40,.523,[7,4],.75)
        self.assertIn(1.25+.523/2,y)
        self.assertIn(.75/48-.125,z)
        self.assertEqual((eps>4).sum(),84*40)
        f = dict(neff=2.6, element_order=2, core_area_um2=.523*.25, quasi_te_fraction=.9)
        self.assertIsNone(reference([f],.5))
        self.assertIsNone(reference([f,dict(f,neff=2.601)],.523))

    def test_signed_and_separate(self):
        t = phases([2.5]*8+[2.6]*16,2.6,1.55)
        self.assertLess(min(t["FEM"]),-6.28)
        self.assertGreater(max(t["mesh"]),6.28)
        self.assertEqual(max(t["span"]+t["quarters"]+t["box"]),0)

    def test_split_retains_all_original_nodes(self):
        for n in (40,56,72):
            y,original,_ = split(n,.523,[7,4],0)
            for q in (.25,.5,.75):
                yy,z,eps = split(n,.523,[7,4],q)
                np.testing.assert_array_equal(y,yy)
                for x in original:
                    self.assertLess(min(abs(z-x)),1e-12)
                self.assertGreater(min(np.diff(z)),1e-5)
                a = np.outer(np.diff(y),np.diff(z))
                self.assertAlmostEqual(a[eps>4].sum(),.25*.523)
