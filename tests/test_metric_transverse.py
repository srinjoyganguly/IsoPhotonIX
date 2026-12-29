import unittest

import numpy as np

from scripts import metric_physical_study as studies
from scripts import metric_transverse as trial
from scripts.finite_grating_metric_grid import mesh
from scripts.grating_mirror import full_plane, positive_count
from scripts.measure_finite_metric import indices
from scripts.calibrate_finite_grating import settings


class Transverse(unittest.TestCase):
    def test_preserve_source_and_interior(self):
        y = mesh(20,"tidy3d")[1]
        b = trial.lateral(y)
        self.assertIs(studies.module(trial.STUDY),trial)
        np.testing.assert_array_equal(b[12:-12],y)
        pml = settings("tidy3d",12)["pml"]
        lo,hi = indices(b,b[0]+pml,b[-1]-pml)
        self.assertEqual((lo,len(b)-1-hi),(7,7))
        self.assertAlmostEqual(b[hi-12],6.33)
        self.assertGreater(b[hi-1],7.37)
        with self.assertRaises(ValueError):
            trial.lateral(y+.01)

    def test_pec_reconstruction_restricts_to_identical_nodes(self):
        wide = np.random.default_rng(9).normal(size=(6,97))
        intersection = full_plane(wide,1,0,8,192,104)[:,11:-11]
        self.assertEqual(positive_count(7,170,92),86)
        original = full_plane(wide[:,:86],1,0,7,170,92)
        np.testing.assert_array_equal(intersection,original)

    def test_match_y_sites_before_integration(self):
        from scripts.review_metric_transverse import restrict
        y = np.arange(47)
        v = np.broadcast_to(y[:-1,None],(1,5,6,2,46,1))
        pair = {"device":({},dict(upper=v,upper_y_edges_um=y))}
        kept = restrict(pair,y[11:-11])["device"][1]["upper"]
        np.testing.assert_array_equal(kept[0,0,0,0,:,0],y[11:-12])
        with self.assertRaises(AssertionError):
            restrict(pair,y[11:-11]+1)
