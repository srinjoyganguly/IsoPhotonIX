"""Checks on synthetic order ranking, stresses and sealed decisions."""
import gzip
import json
import unittest

import numpy as np

from scripts import audit_order_si30 as a

s = a.s
m = s.m


def receipt(kind):
    path = s.o.PLAN.with_name("order-si30-"+kind+".json.gz")
    return json.loads(gzip.decompress(path.read_bytes()))


class SyntheticOrders(unittest.TestCase):
    def test_stresses(self):
        z = s.o.stresses()
        self.assertEqual(z.shape,(29,3))
        np.testing.assert_array_equal(z[0],0)
        for p,metric in [(z[1:15],m.NOISE**2*np.eye(3)),(z[15:],.003**2+.002**2*np.eye(3))]:
            q = np.linalg.solve(metric,p.T).T
            np.testing.assert_allclose((p*q).sum(1),2.5**2,rtol=1e-13)

    def test_nominal_control_and_process_failure(self):
        audit = receipt("audit")
        scores = receipt("validation")
        self.assertEqual(m.sha(a.__file__),audit["script"])
        self.assertEqual(m.sha(s.__file__),scores["script"])
        self.assertEqual(scores["design"],s.PIN)
        self.assertEqual(audit["total"],18*17**2)
        self.assertEqual((audit["nominal"],audit["nominal_ascending"]),(39,0))
        self.assertEqual(audit["stressed"],0)
        self.assertFalse(set(s.FRESH)&set(m.inputs()[1]+s.s.FRESH.tolist()))
        self.assertFalse(scores["passed"])
        for d,row in zip(s.read(),scores["rows"],strict=True):
            self.assertTrue(row["valid"])
            self.assertFalse(row["passed"])
            n,x = [np.array(d[k]) for k in ("index","d")]
            np.testing.assert_allclose(m.means(n,x,s.FRESH),row["means"][1],atol=1e-13)
            for name in ("shared","independent"):
                r = row[name]
                self.assertAlmostEqual(r["lower"],s.s.lower(r["joint"]))
                self.assertLess(r["lower"],.98)
        best,nominal,_,old = scores["rows"]
        self.assertTrue(np.all(np.array(nominal["means"])<=m.LIMITS))
        self.assertGreater(best["means"][1][0],m.LIMITS[0])
        self.assertGreater(best["shared"]["joint"],old["shared"]["joint"])
