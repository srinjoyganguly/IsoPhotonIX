import gzip
import json
import unittest
from pathlib import Path

import numpy as np

from scripts import review_weak_index as w


class TestIndex(unittest.TestCase):
    def test_paths(self):
        a=np.array([[1.49,1.54],[1.50,1.53]])
        v=w.bound(a,np.ones((2,2)),.005)
        self.assertLess(v["change"][0][1],1e-12)
        self.assertGreater(v["lower"],1)
        self.assertFalse(v["within"])

    def test_signed(self):
        d=json.loads(gzip.decompress(w.OUT.read_bytes()))
        for key,p in (("protocol",w.m.PLAN),("worker",w.m.__file__),("review",w.__file__)):
            self.assertEqual(d[key],w.m.digest(Path(p)))
        idx={case:d["indices"][w.m.key(case)] for case in w.m.cases()}
        self.assertEqual(len(idx),50)
        self.assertEqual(w.m.digest(w.FIX),d["recovery"])
        self.assertEqual(len(d["first_curl"]),16)
        self.assertGreater(min(d["first_curl"].values()),1e-7)
        for k in ("curl","H","divergence"):
            self.assertLessEqual(max(d["limits"][k]),1e-7)
        self.assertTrue(d["controls"])
        self.assertEqual(d["failed"],{})
        score=w.compare(idx)
        for k in ("native","raw_failure","halved","propagated"):
            self.assertEqual(score[k],d[k])
        for k,v in score["final"].items():
            np.testing.assert_allclose(v,d["final"][k],atol=1e-12)
        self.assertTrue(d["raw_failure"])
        self.assertFalse(d["halved"])
        self.assertTrue(d["propagated"])
        self.assertFalse(d["qualified"])
