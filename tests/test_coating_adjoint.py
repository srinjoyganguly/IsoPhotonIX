from pathlib import Path
import unittest

import numpy as np

from scripts import coating_adjoint as c


class Coatings(unittest.TestCase):
    def test_matched_limit_and_quarter_wave(self):
        for indices in ([1.,1.,1.],[1.,1.5,2.25]):
            x = [.25/indices[1]]
            power,g = c.adjoint(indices,x,[1.])
            self.assertLess(power[0],1e-29)
            self.assertLess(abs(g[0]),1e-12)
            self.assertAlmostEqual(c.continuity(indices,x,[1.])[1][0],1)

    def test_unequal_sections_and_adjoint(self):
        n = [1.2,1.5,2.1,1.3,2.4,3.1]
        x = np.array([.11,.15,.17,.14])
        waves = [1.,1.5,2.2]
        err = c.audit(n,x,waves)
        self.assertTrue(np.all(np.array(err)<[1e-12,1e-12,2e-6,2e-7]))
        answer,history = c.optimise(n,x,waves,[.1,.2])
        self.assertTrue(np.all((answer>=.1)&(answer<=.2)))
        self.assertTrue(history and np.all(np.diff(history)<=0))

    def test_refinement_and_process_exclusions(self):
        from scripts import refine_coating as f
        out = c.json.loads(f.PLAN.with_name("coating-refinement.json").read_bytes())
        self.assertEqual(out["script"],f.sha(f.__file__))
        self.assertEqual(out["protocol"],f.sha(f.PLAN))
        plan = c.json.loads(c.PLAN.read_bytes())
        fresh = c.json.loads(f.PLAN.read_bytes())["new"]
        for prefix in ("","grid_"):
            a = c.adjoint(plan["indices"],out[prefix+"d_um"],fresh)[0]
            self.assertAlmostEqual(a.mean(),out[prefix+"mean"][2],places=13)
        self.assertTrue(out["passed"])
        self.assertLess(out["mean"][2],out["grid_mean"][2])
        self.assertEqual(out["d_um"][1],plan["bounds"][0])
        self.assertEqual(out["shared"]["count"]+out["shared"]["outside"],1024)

    def test_blind_margin_controls(self):
        from scripts import coating_margin as m
        result = c.json.loads(m.PLAN.with_name("coating-margin.json").read_bytes())
        self.assertEqual(m.f.sha(m.PLAN),result["protocol"])
        self.assertEqual(m.f.sha(m.__file__),result["script"])
        rule = c.json.loads(m.PLAN.read_bytes())
        first = c.json.loads(c.PLAN.read_bytes())
        self.assertFalse(set(rule["fresh"])&set(first["training"]+first["holdout"]))
        self.assertTrue(result["passed"])
        for case in result["cases"].values():
            p = c.adjoint(first["indices"],case["d_um"],rule["fresh"])[0]
            self.assertAlmostEqual(p.mean(),case["means"][1],places=13)
        a = result["cases"]["margin"]
        self.assertGreater(a["means"][1],result["cases"]["nominal"]["means"][1])
        for key in ("shared","independent"):
            self.assertEqual(a[key]["draws"],4096)
            self.assertGreaterEqual(a[key]["wilson95"][0],.98)

    def test_registration_and_strong_baseline(self):
        doc = c.json.loads(c.gzip.decompress(c.PLAN.with_name("coating-adjoint.json.gz").read_bytes()))
        self.assertEqual(doc["protocol"],c.sha256(c.PLAN.read_bytes()).hexdigest())
        self.assertEqual(doc["script"],c.sha256(Path(c.__file__).read_bytes()).hexdigest())
        self.assertTrue(doc["validated"])
        self.assertFalse(doc["design_passed"])
        for key,v in doc["cases"].items():
            p = c.json.loads(c.PLAN.read_bytes())
            a = c.continuity(p["indices"],v["d_um"],p["holdout"])[0]
            np.testing.assert_allclose(a,v["test"],atol=1e-13,rtol=0)
        self.assertLess(doc["cases"]["grid"]["mean"][1],doc["cases"]["adjoint"]["mean"][1])
