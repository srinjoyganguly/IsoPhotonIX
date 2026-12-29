from unittest import TestCase

import numpy as np

from scripts import review_ring_seam as r


class Seam(TestCase):
    def test_signed_normal_phase_and_real_pulse_factor(self):
        x = np.zeros((2,4,1,1))
        x[:,0,0,0] = 2
        x[:,3,0,0] = [1,-1]
        a = r.measures(.5j*x,1j*x,2)
        np.testing.assert_allclose(a,[[.75,.5,.0625,.25],[-.75,.5,-.0625,-.25]])
        np.testing.assert_allclose(r.measures(x,x,2,np.array([[.75,.25]])),[[0,0,.25,.25]])
        self.assertTrue(np.isnan(r.measures(x,x*0,2)[0,:2]).all())

    def test_common_phase_and_interference(self):
        from scripts.ring_seam_residual import metrics
        a = np.ones((2,4,2,2),complex)
        a[:,1] = 0
        a[1,3] *= -1
        q = metrics(a,2j*a,2)
        np.testing.assert_allclose(q[:,0],0)
        np.testing.assert_allclose(q[:,1],.5)
        np.testing.assert_allclose(q[:,2:4],[[0,2],[0,2]])
        np.testing.assert_allclose(q[:,4:6],[[1.25,-.5],[-1.25,.5]])
        pulse = metrics(a.real,2*a.real,2,np.eye(2))
        np.testing.assert_allclose(pulse[:,0],0)
        np.testing.assert_allclose(pulse[:,1],.5)
        np.testing.assert_allclose(pulse[:,4:6],[[.25,.5],[-.25,-.5]])

    def test_original_and_stricter_denominators(self):
        prior = dict(mesh=24,status=("FF"+"-"*16)*2,single=[dict(isolated=i==0) for i in range(18)])
        a = np.ones((7,2,54,4))
        a[:3,0,:,0:2] = [.05,.15]
        a[:,1,0,0] = np.nan
        row = r.summary(a,prior)
        self.assertEqual(row["primary"][0]["upstream_all"],[4,0])
        self.assertEqual(row["primary"][0]["all_fail"],[0,3])
        self.assertEqual(row["with_single"][1]["n"],1)
