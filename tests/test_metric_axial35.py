"""Independent two-pass, no-change and one-way controls, without a GPU."""
import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("scipy"), "Numerical optics environment required")
class TestPitch(unittest.TestCase):
    def setUp(self):
        from scripts import metric_axial35 as study
        self.study = study
        self.p, self.q = np.linspace(-2.1, -1.6, 5), np.linspace(-1.13, -.88, 5)

    def test_predict_rotation_and_signed_delay(self):
        for n in (1, 2):
            with self.subTest(passes=n):
                a = np.linspace(-.1, .1, 5)*1j+.05
                b = .022*np.exp(1j*np.arange(5))
                r35 = a+b*np.exp(1j*n*self.q)
                forecasts = self.study.forecast(a+b, a+b*np.exp(1j*n*self.p), self.p, self.q)
                outcome = self.study.grade(r35, forecasts, [True]*5)
                key = "two_pass" if n == 2 else "one_way"
                self.assertLess(outcome["methods"][key]["rms"], 1e-15)
                self.assertEqual(outcome["supported"], n == 2)
                for i in range(5):
                    mask = [j != i for j in range(5)]
                    self.assertFalse(self.study.grade(r35, forecasts, mask)["supported"])

    def test_no_change_does_not_prove_echo(self):
        base = np.full(5, .01+.03j)
        trial = self.study.forecast(base, base, self.p, self.q)
        self.assertFalse(self.study.grade(base, trial, [True]*5)["supported"])
        badly_conditioned = self.p.copy()
        badly_conditioned[2] = -np.pi
        with self.assertRaisesRegex(ValueError, "separated"):
            self.study.forecast(base, base, badly_conditioned, self.q)
        with self.assertRaises(ValueError):
            self.study.grade(base, trial, [1]*5)
        with self.assertRaises(ValueError):
            self.study.forecast(base, base, self.p, [np.nan]*5)

    def test_registered_dispatch_and_adjacent_margins(self):
        from scripts import metric_physical_study as studies
        from scripts.check_metric_echo import components
        from scripts.review_metric_axial35 import discriminate
        self.assertIs(studies.module(self.study.STUDY),self.study)
        self.assertEqual(studies.arguments(self.study.STUDY),["--etch-z",self.study.STUDY])
        a,b = np.linspace(.02,.09,5), np.linspace(.07,.21,5)*1j
        preds = self.study.forecast(a,b,self.p,self.q)
        forecast = {"predictions":preds}
        measured = {"spectrum":{"s11":preds["two_pass"]}}
        def step(v):
            return {"direct":{"weak_return":{"amplitude_available":[True]*5},
                              "complex_return_delta_magnitude":abs(v-components(preds["two_pass"])).tolist()}}
        score = discriminate(measured,forecast,step(a),step(b))
        self.assertTrue(score["supported"])
        self.assertGreater(score["methods"]["one_way"]["rms_minus_two_pass"],0)
        np.testing.assert_allclose(score["minimum_worse_adjacent_return"],abs(a-b)/2)
        with self.assertRaises(AssertionError):
            discriminate(measured,forecast,step(a+.1),step(b))

    def test_origins_and_pitch(self):
        x = np.linspace(-50, -12, 951)
        y = self.study.refine(x)
        np.testing.assert_array_equal(y[:26], x[:26])
        np.testing.assert_array_equal(y[-26:], x[-26:])
        self.assertAlmostEqual(np.median(np.diff(y)), .035, places=4)
        with self.assertRaises(ValueError):
            self.study.refine(x[::2])
