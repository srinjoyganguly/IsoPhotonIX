from fractions import Fraction
import gzip
import json
import math
import unittest

from scripts import risk_si30 as m


class ProcessBound(unittest.TestCase):
    def contains(self,interval,value):
        self.assertLessEqual(interval.lo,value*m.S)
        self.assertGreaterEqual(interval.hi,value*m.S)

    def test_rounding(self):
        self.contains(m.PI,Fraction('3.141592653589793238462643383279502884197'))
        for i in range(-5,7):
            for j in range(1,9):
                x,y = Fraction(i,3),Fraction(j,7)
                self.contains(m.b(x)*m.b(y),x*y)
                self.contains(m.b(x)/m.b(y),x/y)
        with self.assertRaises(ValueError):
            m.b(1)/m.Box(-2,5)

    def test_periodic_extrema(self):
        for i in range(41):
            for order,f in enumerate((math.cos,math.sin)):
                y = m.trig(m.b(Fraction(i,10)),order)
                self.assertLessEqual(y.lo/m.S,f(i/10)+1e-15)
                self.assertGreaterEqual(y.hi/m.S,f(i/10)-1e-15)
        with self.assertRaises(ValueError):
            m.trig(m.b(5),0)

    def test_mass(self):
        for rho in (9,0):
            p = m.masses(16,rho)
            mass = sum(p(i,j) for i in range(-63,64,2) for j in range(-63,64,2))
            self.assertLess(mass,m.S)
            self.assertGreater(mass,.98*m.S)
            self.assertEqual(p(1,-3),p(-1,3))
            if rho:
                self.assertGreater(p(1,3),p(1,-3))

    def test_exclusion(self):
        d = json.loads(gzip.decompress(m.PLAN.with_name('risk-si30.json.gz').read_bytes()))
        self.assertEqual(d['script'],m.previous.m.sha(m.__file__))
        self.assertEqual(d['protocol'],m.previous.m.sha(m.PLAN))
        for row in d['masses']['512']:
            self.assertGreater((row[2]+row[3])*50,m.S)
            self.assertLess(sum(row),m.S)
        self.assertEqual(d['excluded'],[True,True])
