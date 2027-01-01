from fractions import Fraction as F
import gzip
import json
import unittest

from scripts import envelope_mat01 as e


class DampedPoles(unittest.TestCase):
    def test_all_published_triples(self):
        actual = e.run()
        report = json.loads(gzip.decompress(e.PLAN.with_name("envelope-mat01.json.gz").read_bytes()))
        for key in ("plan","script","cases"):
            self.assertEqual(json.loads(json.dumps(actual[key])),report[key])
        self.assertEqual([c["constrained"] for c in report["cases"]["held"]],[6,0])

    def test_exact_edges_and_unbounded_side(self):
        # b² in [16,64] cycles²/um² gives exactly 125 to 250 nm.
        for x,r,expected in [(40,24**2,(125000,250000,1)),
                             (4,16,(353553,None,0)),
                             (10,100*F(15,64),(None,None,2))]:
            result = e.interval(F(x),F(r))
            e.verify_interval(F(x),F(r),result)
            if expected[0] is not None:
                self.assertEqual(result,expected)
            self.assertEqual(result[2],expected[2])
            with self.assertRaises(ArithmeticError):
                e.verify_interval(F(x),F(r),(*result[:2],result[2]+1))
        # With x=10 and b²=35/4 at the damping threshold m=2, the
        # equality (b²-x)² + x*b²/m² = R holds without approximation.
        self.assertEqual((F(35,4)-10)**2+10*F(35,16),100*F(15,64))
        self.assertEqual(e.interval(F(10),100*F(15,64)+F(1,10**16))[2],1)
        with self.assertRaises(ValueError):
            e.interval(F(1),F(0))

    def test_one_mode_attains_bound(self):
        # q(x)=(5-x)²+2x. At x=3 and x=5 denominators match.
        data = [(F(x),F(1,(5-x)**2+2*x),F(1,(5-x)**2+2*x)) for x in (5,4,3)]
        rho,d = e.triple(data,0,1,2)
        self.assertEqual(rho,F(9,10))
        self.assertEqual(d*rho/(1-rho),9)
        with self.assertRaises(ValueError):
            e.triple(data,2,1,0)

    def test_increasing_loss_and_closed_overlap(self):
        rows = [(F(j,100),F(36,10),F(6,1000)) for j in range(75,80)]
        report = e.assess(rows,range(5),False)
        self.assertEqual(report["total"],10)
        self.assertEqual(report["constrained"],0)
        self.assertEqual(report["disjoint"],[])
        self.assertEqual(e.disjoint([(0,8,None),(1,4,8),(2,1,4),(3,7,10)]),[2,3])

    def test_passive_sums(self):
        check = e.controls([(F(j,1000),) for j in range(740,841,5)])
        self.assertGreater(check["active"],0)
        self.assertLessEqual(max(check["errors"]),1e-10)
