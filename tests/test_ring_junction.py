"""Fail closed on broken launch or receiver registration."""
import gzip
import json
import unittest

import numpy as np

from scripts import measure_ring_junction as run
from scripts import reduce_ring_junction as review


class Junction(unittest.TestCase):
    def test_all_meshes_gates_and_rejections_survive_public_export(self):
        file=run.PROTOCOL.with_name("ring-junction.json.gz")
        receipt=json.loads(gzip.decompress(file.read_bytes()))
        self.assertEqual(receipt["protocol_sha256"],review.sha(run.PROTOCOL))
        self.assertEqual(receipt["reducer_sha256"],review.sha(review.__file__))
        self.assertEqual(receipt["order"],[23,24,25])
        self.assertEqual([e["steps"] for e in receipt["excluded"]],[0])
        self.assertEqual([r["mesh"] for r in receipt["records"]],[24,28])
        for r in receipt["records"]:
            expected={(a,d) for a in run.SITES for d in ("+x","-x")}
            for p in r["passages"]:
                expected.remove((p["angle_deg"],p["launch"]))
                self.assertEqual(len(p["bands"]),2)
                self.assertEqual(len(p["packets"]),18)
                for b in p["bands"]:
                    for t,z in zip(p["packets"],b["windows"],strict=True):
                        self.assertEqual(len(z["orders"]),3)
                        allowed=t["isolated"] and t["centre_clear"] and t["flanks_clear"]
                        if p["launch"]=="+x":
                            allowed=allowed and t["loaded"]["isolated"]
                        self.assertEqual(z["joint_eligible"],allowed)
                        self.assertIs(z["joint_pass"],False if allowed else None)
                if p["angle_deg"]==180 and p["launch"]=="+x":
                    held=p["bands"][1]["windows"][4]["loaded"]
                    self.assertLess(held["net"],0)
                    self.assertGreater(held["flux_error"],.05)
                    self.assertGreater(held["field_error"],.15)
            self.assertFalse(expected)

    def test_centre_and_flanks_have_distinct_time_guards(self):
        g=dict(shape=[332,306,96],ports=[[58,27,23],[274,27,23]],half_ap=25,
               ring_x_shift_cells=.5,vertical_center_shift_cells=.5,pml=18,
               radius_um=3.1,bus_y_um=3.6,resolution=28,source_x=36)
        obs=run.receivers(g,"forward")
        def masks(loc,flanks):
            return review.gate_mask(review.terminal(g,obs,loc,4.543714,flanks))
        self.assertTrue(all(masks(180,False)))
        self.assertTrue(all(masks(225,True)))
        self.assertEqual(np.flatnonzero(np.logical_not(masks(180,True))).tolist(),[8])

    def test_prediction_rejects_wrong_flux_and_wrong_phase(self):
        v=np.ones((4,2,2),complex)
        v[2]*=-1
        pulse=np.array([1.,0.])
        def trial(factor,sign=0):
            return review.against_loaded(np.array([v,v,v]),v*factor,pulse,
                                         pulse*factor,0.,1.,sign)["numerical_pass"]
        self.assertTrue(trial(1.))
        self.assertFalse(trial(1.,1))
        self.assertFalse(trial(np.exp(.051j)))
        self.assertFalse(trial(1.03))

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
