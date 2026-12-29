import unittest

import numpy as np

from scripts import metric_physical_study as studies, metric_sheet as trial
from scripts.calibrate_finite_grating import sampled_gaussian_fields
from scripts.finite_grating_metric_grid import mesh


class Sheet(unittest.TestCase):
    def test_equal_amplitude_prediction_preserves_actual_power(self):
        from scripts.review_metric_sheet import change
        old = dict(incident_power=[2.]*5, power=[.25]*5)
        new = dict(incident_power=[.75]*5, power=[.2]*5)
        record = change(old,new,.5,[.24]*5,references_settled=True)
        pending = change(old,new,.5,[.24]*5,references_settled=False)
        self.assertIsNone(pending["forecast_1500"])
        self.assertEqual(pending["incident_at_equal_amplitude"],record["incident_at_equal_amplitude"])
        self.assertTrue(record["forecast_1500"])
        np.testing.assert_allclose(record["incident_relative_change"],-.625)
        np.testing.assert_allclose(record["incident_at_equal_amplitude"],.5)
        np.testing.assert_allclose(record["guided_at_equal_amplitude"],.2)
        np.testing.assert_allclose(np.add(record["incident_contribution_pp"],
                                          record["guided_contribution_pp"]),-5.)
        new["incident_power"][0] = .5
        self.assertFalse(change(old,new,.5,[.24]*5,references_settled=True)["forecast_1500"])
        with self.assertRaises(ValueError):
            change(old,new,0,[.24]*5,references_settled=True)

    def test_placement_and_source(self):
        self.assertIs(studies.module(trial.STUDY),trial)
        self.assertIn(trial.STUDY,studies.COLLECTIONS)
        x,y,_=mesh(20,"tidy3d")
        from scripts.review_metric_sheet import verify_beam, array_sha
        xx,yy=trial.taper_grid(x),trial.lateral(y)
        x,y=xx[1052:1803],yy[8:-8]
        self.assertAlmostEqual(y[-1],7.37814285714)
        x,y=[(v[1:]+v[:-1])/2 for v in (x,y)]
        e,h=sampled_gaussian_fields(x,y,3.6,5.4,14.5)
        d=np.zeros((2,3,750,96,1),np.float32)
        def check():
            return trial.proof(x,y,e,h,d)
        data=check()
        beam=np.stack((e,h))
        tail=verify_beam(xx,yy,array_sha(beam))
        self.assertAlmostEqual(tail,1-data["sheet_gain"]**2)
        beam[:,:,:,:11]=beam[:,:,:,-11:]=0
        with self.assertRaisesRegex(ValueError,"full Gaussian"):
            verify_beam(xx,yy,array_sha(beam))
        self.assertAlmostEqual(data["sheet_gain"],.99570673878)
        self.assertLess(data["sheet_error"],1e-6)
        d[0,1,0,-1]=1
        with self.assertRaises(ValueError):
            check()
        d.fill(0)
        with self.assertRaises(ValueError):
            trial.proof(x,y,-e,h,d)
        e[1,0,0]=0
        with self.assertRaises(AssertionError):
            check()
