import gzip
import json
from math import erfc,exp,sqrt
import unittest

from scripts import cylinder_si30 as c


class CoatingCover(unittest.TestCase):
    def test_mass(self):
        actual = (erfc(1.9/sqrt(2))-erfc(3.5/sqrt(2)))*(1-exp(-1.62))/2
        lower = (.065*1.9/4.61-.001/3.5)*.8
        self.assertGreater(actual,lower)
        self.assertGreater(lower,.02)

    def test_cover(self):
        data = b''.join(f'{i} 1 8:0:1\n'.encode() for i in range(256))
        self.assertEqual(c.cover(data)['leaves'][0],256)
        with self.assertRaises(ValueError):
            c.cover(data.replace(b'8:',b'9:',1))
        d = json.loads(gzip.decompress(c.PLAN.with_name('cylinder-si30.json.gz').read_bytes()))
        self.assertEqual(d['cpp'],c.m.sha(c.SOURCE))
        self.assertEqual(d['script'],c.m.sha(c.__file__))
        self.assertEqual([r['bits'] for r in d['rows']],[36,40])
        self.assertEqual(d['excluded'],all(r['leaves'][0]==0 for r in d['rows']))
