from importlib.util import find_spec
from inspect import getsource
import unittest


@unittest.skipUnless(find_spec("scipy"), "uses the sparse guide eigensolver")
class QuarterAudit(unittest.TestCase):
    def test_audit_preserves_original_protocol(self):
        from scripts import review_quarter01 as q
        source = getsource(q.old.audit)
        self.assertEqual(source.count('["0.0"]'),1)
        self.assertEqual(source.replace('["0.0"]','["0.25"]'),getsource(q.audit))
        self.assertEqual(q.digest(q.spec.TARGET),q.spec.FINGERPRINT)
        prior = q.record(q.spec.TARGET)
        self.assertEqual(prior["plan"],q.digest(q.spec.PLAN))
        for case in prior["meshes"].values():
            self.assertEqual(set(case["motion_nm"]),{"straight","with_bend","even_harmonic","stationary"})
            self.assertLessEqual(case["max_crop_spread"],.0008)

    def test_preserve_exclusions_and_source_failures(self):
        from scripts import review_quarter01 as q
        decision = dict(central_pass=True,powers_complete=True,
                        all_powers_pass=True,phase_pass_each_channel=True)
        self.assertTrue(q.strict(decision))
        for name in decision:
            self.assertFalse(q.strict({**decision,name:False}))
        self.assertFalse(q.old.bounds(-1.9,{"broad":[-2.21,-1.89]})["broad"]["passed"])

    def test_angular_registration_levels(self):
        from scripts import angular01 as a
        rows = list(a.cases())
        self.assertEqual(len(set(n for n,*_ in rows)),24)
        self.assertEqual(len([1 for n,_,_,_ in rows if n.endswith("dual")]),2)
        for n,i,j,h in rows:
            if h!=1:
                self.assertIn(i,(3,4))
                self.assertIn(h,(0,2))
