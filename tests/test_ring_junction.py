"""Fail closed on broken launch or receiver registration."""
import unittest

import numpy as np

from scripts import measure_ring_junction as run


class Junction(unittest.TestCase):
    def test_negative_anchor_is_exact(self):
        e=np.zeros((3,1,2,2),np.complex64)
        e[1]=-1
        h=1j*np.ones_like(e)
        a,b,phase=run.positive_ey(e,h)
        self.assertEqual(phase,-1)
        np.testing.assert_array_equal(b,0)
        np.testing.assert_array_equal(a[1],1)
        with self.assertRaises(ValueError):
            run.positive_ey(e*0,h)

    def test_apertures_and_reversal(self):
        g=dict(shape=[284,262,84],ports=[[49,23,20],[235,23,20]],half_ap=22,
               ring_x_shift_cells=.5,vertical_center_shift_cells=.5,
               radius_um=3.1,bus_y_um=3.6,resolution=24,source_x=30)
        a=run.geometry(g,"forward")
        b=run.geometry(g,"reverse")
        self.assertEqual(a["source_x"]+b["source_x"],285)
        self.assertEqual(a["ports"][::-1],b["ports"])
        obs=run.receivers(g,"forward")
        opposite=run.receivers(g,"reverse")
        self.assertEqual(obs["xyz_grid"].shape,(13,28,28,3))
        np.testing.assert_array_equal(obs["xyz_grid"][:-1],opposite["xyz_grid"][:-1])
        np.testing.assert_allclose(np.rad2deg(obs["theta"][1:-1:3]),run.SITES)
        with self.assertRaises(ValueError):
            run.receivers(dict(g,ports=[[49,195,20],[235,195,20]]),"reverse")
        with self.assertRaises(ValueError):
            run.geometry(dict(g,ring_x_shift_cells=0),"forward")
