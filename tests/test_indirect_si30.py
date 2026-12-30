import gzip
import json
from pathlib import Path
import unittest

from scripts import indirect_si30 as m


class Indirect(unittest.TestCase):
    def test_channels(self):
        p = list(map(m.D,'1 2 .05 3 .01 2 1.1'.split()))
        for s in (-1,1):
            v,negative = m.target(p,800,s)
            self.assertEqual(negative,s==-1)
            self.assertAlmostEqual(float(v),m.audit([p],800,s)[0],14)
        with self.assertRaises(ValueError):
            m.target(p,1300,1)

    def test_scores(self):
        path = m.proj.DOC/'indirect-si30.json.gz'
        a = json.loads(gzip.decompress(path.read_bytes()))
        self.assertFalse(a['qualified'])
        self.assertEqual(a['code'],m.t.sha256(Path(m.__file__).read_bytes()).hexdigest())
        for s,d in a['rows'].items():
            value = int(s=='1')
            self.assertEqual(d['scores']['S'],[[value,128*value]]*11)
            self.assertEqual(d['negative'],[64*(1-value)]*11)
