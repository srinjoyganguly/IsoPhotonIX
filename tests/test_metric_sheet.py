import unittest

import numpy as np

from scripts import metric_physical_study as studies, metric_sheet as trial
from scripts.calibrate_finite_grating import sampled_gaussian_fields
from scripts.finite_grating_metric_grid import mesh


class Sheet(unittest.TestCase):
    def test_placement_and_source(self):
        self.assertIs(studies.module(trial.STUDY),trial)
        self.assertIn(trial.STUDY,studies.COLLECTIONS)
        x,y,_=mesh(20,"tidy3d")
        x=trial.taper_grid(x)[1052:1803]
        y=trial.lateral(y)[8:-8]
        self.assertAlmostEqual(y[-1],7.37814285714)
        x,y=[(v[1:]+v[:-1])/2 for v in (x,y)]
        e,h=sampled_gaussian_fields(x,y,3.6,5.4,14.5)
        d=np.zeros((2,3,750,96,1),np.float32)
        def check():
            return trial.proof(x,y,e,h,d)
        data=check()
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
