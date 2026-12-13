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

    def test_nominal_gaussian_remains_a_stress_test(self):
        # The symmetric shortest gate itself cuts the ideal displaced envelope.
        t=np.linspace(0,90,901)
        pulse=np.exp(-.5*(acquire.WIDTH*(t-45))**2)
        result=[read.packet(t,pulse,45,h,d) for h,d in read.SHORT]
        self.assertAlmostEqual(result[0]["edge_ratio"],np.exp(-.5*(6*.28)**2))
        self.assertEqual([i for i,v in enumerate(result) if not v["isolated"]],[0,2])
        self.assertAlmostEqual(1+np.sqrt(2*np.log(5))/.28,7.40758,places=4)

    def test_overlap_blocks_a_strong_counterwave_claim(self):
        def window(powers):
            return dict(amplitudes_ri=read.encode(np.array(powers,dtype=complex)), direction_ok=True,
                        opposite_share=read.wrong_fraction(np.array(powers,dtype=complex),0),
                        orders=[dict(check=True,sign_consistent=True)]*3)
        controls=[]
        for sign,pair in enumerate(([1,0],[0,1])):
            ctrl=dict(path=read.PRIMARY[sign],current_count=9,bands=[dict(windows=[window(pair) for _ in range(9)])])
            for w in ctrl["bands"][0]["windows"]:
                w["opposite_share"]=0.
            read.evaluate(ctrl,None)
            controls.append(ctrl)
        row=dict(path="ccw",angle_deg=0,current_count=9,bands=[dict(windows=[window([1,.3]) for _ in range(9)])],
                 packet=[dict(isolated=True,opposite_isolated=True) for _ in range(9)])
        read.evaluate(row,{0:controls})
        self.assertTrue(row["bands"][0]["summary"]["strong_simultaneous_reverse_claim"])
        row["packet"][4]["opposite_isolated"]=False
        read.evaluate(row,{0:controls})
        self.assertFalse(row["bands"][0]["summary"]["strong_simultaneous_reverse_claim"])
