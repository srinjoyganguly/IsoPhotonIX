"""Physical and offline tests for the bend calibration and shortened source."""
import csv
import gzip
import io
import json
import unittest
import numpy as np

from scripts import measure_bend_isolation as acquire
from scripts import reduce_bend_isolation as read


class BendIsolationTest(unittest.TestCase):
    def test_clockwise_cannot_move_or_empty_aperture(self):
        for m, shape, port in [(24,(284,262,84),(49,23,20)),(28,(332,306,96),(58,27,23))]:
            x,y,z = port
            half=round(.9*m)
            top=(x,shape[1]-y-2*half,z)
            g = dict(shape=shape,resolution=m,ports=[port,port,top,top],
                     bus_y_um=3.6,radius_um=3.1,half_ap=half,
                     ring_x_shift_cells=.5,vertical_center_shift_cells=.5)
            lower = acquire.geometry(g,"ccw")
            upper = acquire.geometry(g,"cw")
            self.assertEqual(upper["ports"][0][1],top[1]-m//2)
            self.assertEqual(lower["ports"][0][1],y+m//2)
            with self.assertRaises(ValueError):
                acquire.aperture(upper,"cw")
            down=acquire.aperture(g,"ccw")
            up=acquire.aperture(g,"cw")
            self.assertEqual(up["xyz_grid"].shape[0],9)
            self.assertGreaterEqual(len(up["u_um"]),m)
            for name in down:
                np.testing.assert_array_equal(up[name],down[name])

    def test_known_pair_and_singular_response(self):
        ccw=np.array([1.,.01j])
        cw=np.array([.02,1.])
        for signal in ([1.,0.],[0.,1.],[.8j,-.7]):
            measured=ccw*signal[0]+cw*signal[1]
            result,cond=read.demix(3j*ccw,5*cw,measured)
            np.testing.assert_allclose(result,signal,atol=1e-14)
            self.assertLess(cond,2)
        self.assertEqual(read.demix(ccw,ccw,ccw),(None,None))
        self.assertEqual(read.demix(np.zeros(2),cw,ccw),(None,None))
        self.assertAlmostEqual(read.wrong_fraction(ccw,0),.0001/1.0001)
        with self.assertRaises(ValueError):
            read.wrong_fraction(np.zeros(2),1)

    def test_edge_and_offset_masks(self):
        t=np.arange(0,80,.25)
        peak=lambda t0:np.exp(-.5*((t-t0)/3)**2)
        self.assertTrue(read.packet(t,peak(25),25,10,0)["isolated"])
        self.assertFalse(read.packet(t,peak(25),25,4,0)["isolated"])
        self.assertFalse(read.packet(t,peak(32),25,20,0)["isolated"])
        with self.assertRaises(ValueError):
            read.packet(t,peak(1),1,20,0)

    def test_profiles_separate_time_and_space(self):
        def width():
            return .14
        self.assertEqual(acquire.shortened(width)(),.28)
        with self.assertRaises(ValueError):
            acquire.shortened(width)
