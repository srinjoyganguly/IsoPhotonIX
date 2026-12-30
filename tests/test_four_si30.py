from fractions import Fraction as F
import gzip
import json
from math import factorial
import unittest

from scripts import four_si30 as p


class Four(unittest.TestCase):
    def test_mass(self):
        def square(x,h):
            z = F(x)**2
            s = sum(z**k/factorial(k) for k in range(60))
            top = s+z**60/factorial(60)/(1-z/61)
            return 2*F('3.14')*s*F(h)**2,2*F(22,7)*top*F(h)**2
        self.assertLess(square('1.9','.065')[1],1)
        self.assertGreater(square('3.5','.001')[0],1)
        self.assertGreater(square('2.1','.045')[0],1)
        axial = F('.065')*F('1.9')/F('4.61')-F('.001')/F('3.5')
        ball = 1-2*F('.045')*(F('2.1')+1/F('2.1'))
        self.assertGreater(axial*ball,F('.02'))

    def test_coverage(self):
        self.assertEqual(p.verify(b'-1 1 0:0:1',-1)[0][0],1)
        with self.assertRaises(ValueError):
            p.verify(b'2 1 13:2:1',2)
        d = json.loads(gzip.decompress(p.PLAN.with_name('four-si30.json.gz').read_bytes()))
        self.assertEqual(d['cpp'],p.m.sha(p.SOURCE))
        self.assertEqual(d['script'],p.m.sha(p.__file__))
        self.assertEqual([r['bits'] for r in d['rows']],[36,40])
        self.assertEqual(d['excluded'],[True,True])
        for i in (0,1):
            self.assertEqual(d['excluded'][i],all(not r['leaves'][i][0] for r in d['rows']))
