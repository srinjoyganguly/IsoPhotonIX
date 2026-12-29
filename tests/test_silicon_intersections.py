import gzip
from hashlib import sha256
import json
from pathlib import Path
import unittest

from scripts import check_silicon_intersections as s


class SiliconIntersections(unittest.TestCase):
    def test_inclusive_contact_and_relative_limit(self):
        q = s.Q(1,10000)
        self.assertEqual(s.bounds([(40*q,50*q)],True),(45*q,45*q))
        for a,b in ((40,51),(17,24)):
            lo,hi = s.bounds([(a*q,b*q)],True)
            self.assertGreater(lo,hi)
            lo,hi = s.bounds([(a*q,b*q)])
            self.assertLess(lo,hi)
        self.assertEqual(s.bounds([(17*q,23*q)],True),(391*q/20,391*q/20))
        with self.assertRaises(ValueError):
            s.bounds([(q,2*q)])

    def test_provenance_and_negative_results(self):
        record = json.loads(gzip.decompress((s.DOC/"silicon-intersections.json.gz").read_bytes()))
        self.assertEqual(record["protocol"],sha256(s.PLAN.read_bytes()).hexdigest())
        self.assertEqual(record["script"],sha256(Path(s.__file__).read_bytes()).hexdigest())
        for name,digest in json.loads(s.PLAN.read_bytes())["inputs"].items():
            s.checked(s.DOC/name,digest)
        masks = record["feasible_plus"]
        for group,counts in [("JWS",[8,9,11,0]),("WS",[11,11,11,6]),("JS",[14,16,20,0])]:
            self.assertEqual([v.count("+") for v in zip(*masks[group].values())],counts)
        for nm in ("810","830"):
            self.assertEqual(masks["JWS"][nm],"--+-")
            self.assertEqual(masks["WS"][nm],"++++")
        self.assertEqual(masks["WS"]["780"],"+++-")
        self.assertEqual(masks["JS"]["795"],"----")
        self.assertIn(795,record["J_oxide_anchors"])
        score = record["frozen_failures"]["single_wafer/wang_root_absorption"]
        self.assertEqual(score,dict(central_misses=[],impossible_endpoints=[745,755,765],
                                    feasible_endpoint_misses=[775,785]))
