import gzip
import json
import unittest

import numpy as np

from scripts import check_bend_time_reconstruction as study


class TwoPlaneTest(unittest.TestCase):
    def test_counterpropagating_separation_with_heldout_centre(self):
        t=np.arange(0,120,.125)
        width=.28
        ng=4.58
        omega=study.OMEGA
        slope=3.1*ng
        def field(angle):
            # Closed form: opposite phase and group-delay shifts.
            theta=np.deg2rad(angle)
            f=np.exp(-.5*(width*(t-50-theta*slope))**2)*np.cos(omega*t-24*theta)
            b=.2*np.exp(-.5*(width*(t-54+theta*slope))**2)*np.cos(omega*t+24*theta+.4)
            return np.column_stack([f+.05*b,b-.1*f])
        inputs=np.stack([field(q) for q in (-2,0,2)],axis=1)
        held,predicted,result=study.recover(t,inputs,ng,24)
        np.testing.assert_allclose(predicted,held,atol=1e-11)
        expected=study.recover(t,inputs @ np.linalg.inv([[1,-.1],[.05,1]]),ng,24)[0]
        np.testing.assert_allclose(result,expected,atol=1e-11)
        inputs[:,1]*=.5
        changed,again,output=study.recover(t,inputs,ng,24)
        np.testing.assert_allclose(changed,.5*held)
        np.testing.assert_allclose(again,predicted)
        np.testing.assert_allclose(output,result)

    def test_invalid_or_degenerate_channels(self):
        with self.assertRaises(ValueError):
            study.project_pair(np.ones(2),np.ones(2),np.array([0,np.pi/2]))
        with self.assertRaises(ValueError):
            study.recover(np.array([1,2,4]),np.ones((3,3,2)),4.5,24)
        self.assertEqual(study.filter_band(np.array([0.]))[0],0.)

    def test_missing_or_unstable_control_rejects_gain(self):
        control=lambda direction: dict(path=direction,angle_deg=0,baseline=dict(opposite_energy_share=.01),
                                      orders=[dict(order=k,opposite_energy_share=.002,joint_error=.01) for k in (23,24,25)])
        cw,ccw=control("cw"),control("ccw")
        device=dict(angle_deg=0,path="cw",baseline=dict(passed=1),orders=[dict(order=k,passed=6,joint_error=.05) for k in (23,24,25)])
        self.assertTrue(study.accepted(device,[cw,ccw]))
        self.assertFalse(study.accepted(device,[cw]))
        ccw["orders"][1]["joint_error"]=.18
        self.assertFalse(study.accepted(device,[cw,ccw]))

    def test_all_measured_masks_and_sites(self):
        with gzip.open(study.EVIDENCE/"bend-time-reconstruction.json.gz") as f:
            report=json.load(f)
        self.assertEqual(report["worker_sha256"],study.base.sha(study.__file__))
        self.assertEqual(report["protocol_sha256"],study.base.sha(study.PROTOCOL))
        self.assertEqual(report["prior_sha256"],study.base.sha(study.PRIOR))
        passed=[]
        for group in report["measurements"]:
            self.assertEqual(len(group["controls"]),6)
            self.assertEqual(len(group["loaded"]),4)
            for site in group["controls"]+group["loaded"]:
                for row in [site["baseline"],*site["orders"]]:
                    self.assertEqual(len(row["edges"]),9)
                    count=sum(edge<=.2 and abs(offset)<=6 for edge,offset in
                              zip(row["edges"],row["peaks_um_c"],strict=True))
                    self.assertEqual(row["passed"],count)
            for p in group["loaded"]:
                self.assertEqual(study.accepted(p,group["controls"]),p["supported_improvement"])
                if p["supported_improvement"]:
                    self.assertLess(max(q["channel_errors"][1] for q in p["orders"]),.05)
                    passed.append((group["mesh"],p["angle_deg"]))
        self.assertEqual(passed,[(28,-45),(28,45)])
