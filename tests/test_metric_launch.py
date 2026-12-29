import gzip
import json
import unittest

import numpy as np

from scripts import check_metric_launch as m


class Launch(unittest.TestCase):
    def test_tight_bound(self):
        d,p=.08,.12
        a=np.array([1.,0.])
        b=np.array([np.sqrt(1-d*d),d])
        row=np.sqrt([p,1-p])*[1,-1]
        self.assertAlmostEqual(m.distance(a,b),d)
        self.assertAlmostEqual(m.decrease(p,d),p-(row@b)**2)
        self.assertEqual(m.decrease(p,1),p)
        with self.assertRaises(ValueError):
            m.decrease(-1,d)

    def test_archive(self):
        v=json.loads(gzip.decompress((m.DOC/"finite-fiber-launch.json.gz").read_bytes()))
        self.assertEqual(v["worker"],m.digest(m.__file__))
        self.assertEqual(v["protocol"],m.digest(m.PLAN))
        a,b,c=v["cases"]
        self.assertTrue(v["sensitive"])
        self.assertLess(v["conditional_max_decrease1500"],min(v["excess1500"]))
        for x,y,z in zip(a["data"],b["data"],c["data"],strict=True):
            self.assertLess(x[1],x[2])
            self.assertLess(x[3],1e-11)
            self.assertLess(abs(x[1]-y[1]),.002)
            self.assertGreater(abs(z[1]-x[1]),.002)
            self.assertLess(abs(z[5]-x[1]),.002)
            self.assertLess(z[2],z[1])
            self.assertLess(z[3],z[4])
        self.assertEqual(v["nested"],m.digest(m.DOC/"finite-fiber-launch-nested.json"))
