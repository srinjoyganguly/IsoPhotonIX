"""Guards on the withheld grating mesh and the predeclared factorial contrast."""
import json
import unittest

import numpy as np

from scripts import metric_far01 as trial


class FarTaper(unittest.TestCase):
    def test_mesh_preserves_near_join_and_exterior(self):
        x = np.arange(-1230, -320, dtype=float)*.04
        i = 5+482
        j = i+418
        grid = trial.refine(x)
        np.testing.assert_array_equal(grid[:i+1], x[:i+1])
        np.testing.assert_array_equal(grid[-len(x[j:]):], x[j:])
        self.assertEqual(len(grid)-len(x), 139)
        widths = np.diff(grid)
        self.assertTrue(np.all(widths > .0299))
        self.assertLessEqual(np.max(np.abs(np.diff(np.log(widths)))), np.log(1.15))
        for changed in (grid, np.delete(x, j-3), x[5:]):
            with self.assertRaises(ValueError):
                trial.refine(changed)
        with self.assertRaises(ValueError):
            trial.vertical([], "taper-split")

    def test_synthetic_phase_and_independent_early_contributions(self):
        phase = {key:np.exp(1j*r*np.arange(1,6)) for key,r in zip("cnbf",(0.,.4,-.33,-.1))}
        a, near, far, delay = .1+.05j, .03j, -.02, .06-.015j
        local = dict(c=a, n=a+near, b=a+near+far)
        full = {k:v+delay*phase[k] for k,v in local.items()}
        prompt, plain, predicted = trial.factorial(local,full,phase)
        np.testing.assert_allclose(prompt,a+far,atol=1e-14,rtol=0)
        np.testing.assert_allclose(predicted,a+far+delay*phase["f"],atol=1e-14,rtol=0)
        self.assertGreater(np.max(abs(predicted-plain)),.005)

    def test_ineligibility_and_failure_on_just_one_cut(self):
        from scripts.review_far01 import CONTROLS, grade
        series = np.ones((5,19),complex)*(.001-.018j)
        time = np.arange(360,2521,120)
        exact = trial.column(series[:,0])
        models = {name:trial.column(series[:,0]+.01j) for name in CONTROLS}
        models.update({f"late_{n}":exact for n in trial.CUTS})
        pred = dict(models=models,early={str(n):exact for n in trial.CUTS})
        def run(mask=(True,)*5):
            return grade(series,time,pred,mask)
        self.assertTrue(run()["supported"])
        self.assertFalse(run([True]*4+[False])["supported"])
        models["one_way"] = exact
        self.assertTrue(run()["all_late_pass"])
        self.assertFalse(run()["lower_rms_all"])
        models["late_1200"] = trial.column(series[:,0]+.00501j)
        self.assertFalse(run()["all_late_pass"])
        self.assertTrue(run()["early_all_pass"])
        series[4,7] += .006
        self.assertFalse(run()["early_all_pass"])
        models.pop("two_pass")
        with self.assertRaises(ValueError):
            run()

    def test_prior_forecast_unchanged(self):
        self.assertEqual(trial.sha(trial.FORECAST),"bcd3cdb351e0888880847888d5b5e8fde06d531c30a219e32d1c30313be4eb1f")
        data = json.loads(trial.FORECAST.read_bytes())
        self.assertEqual(data["plan"],trial.sha(trial.PROTOCOL))
        self.assertEqual(data["worker"],trial.sha(trial.Path(trial.__file__)))
        for cut in trial.CUTS:
            self.assertEqual(len(data["early"][str(cut)]["real"]),5)
            self.assertEqual(len(data["models"][f"late_{cut}"]["imag"]),5)
