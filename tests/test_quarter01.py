from importlib.util import find_spec
from inspect import getsource
import unittest


@unittest.skipUnless(find_spec("scipy"), "uses the sparse guide eigensolver")
class QuarterAudit(unittest.TestCase):
    def test_trajectory_comparison_checks_dtype_sign_and_members(self):
        from io import BytesIO
        import numpy as np
        from scripts.review_quarter_recovery import compare_arrays
        def sample(**arrays):
            f = BytesIO()
            np.savez(f, **arrays)
            f.seek(0)
            return np.load(f,allow_pickle=False)
        with sample(x=[0.]) as a, sample(x=[-0.]) as signed, sample(x=[0]) as integer, sample(y=[0.]) as other:
            self.assertEqual(compare_arrays(a,a)["mismatched"],[])
            self.assertEqual(compare_arrays(a,signed)["mismatched"],["x"])
            self.assertEqual(compare_arrays(a,integer)["mismatched"],["x"])
            with self.assertRaises(ValueError):
                compare_arrays(a,other)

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

    def test_quadrature_preserves_low_harmonics(self):
        import numpy as np
        from scripts.review_angular01 import rules
        x=np.array([1,-1,-1,-7/25,-7/25,7/25,7/25])
        for k,want in enumerate((1.,0.,.5,0.)):
            forecasts=rules(np.stack([x**k]*2,axis=1))
            for n,(label,d) in enumerate(forecasts.items()):
                self.assertEqual(d.shape,(2,)*(n+1))
                if n>=k:
                    np.testing.assert_allclose(d,want,rtol=0,atol=1e-13)

    def test_angular_registration_levels(self):
        from scripts import angular01 as a
        rows = list(a.cases())
        self.assertEqual(len(set(n for n,*_ in rows)),24)
        self.assertEqual(len([1 for n,_,_,_ in rows if n.endswith("dual")]),2)
        for n,i,j,h in rows:
            if h!=1:
                self.assertIn(i,(3,4))
                self.assertIn(h,(0,2))
