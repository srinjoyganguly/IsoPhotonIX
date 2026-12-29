"""Pure CPU checks on the signed pulse replay and retained eligibility."""
import gzip
import json
import unittest

import numpy as np

from scripts import check_ring_pulse as study


class RingPulse(unittest.TestCase):
    def test_real_power_parseval_self_and_interference(self):
        # A=(1,2,3,4), D=(2,1,1,-2), nonzero straight field.
        # Include DC and alternating samples to exercise even and odd endpoint weights.
        for n in (8,9):
            x = np.arange(n)
            a = (1+(-1.)**x+x/8)[:,None,None,None]
            signals = [a*np.array(v)[:,None,None] for v in
                       ([1,1,0,2],[2,3,3,6],[4,4,4,4])]
            w = np.array([np.ones(n), (x+1)/n])
            values,traces = study.transport(signals,w,.5,2,[0,1])
            exact = a.ravel()[:,None]**2*np.array([-2,-6,-5,-4,5,-3])/8
            np.testing.assert_allclose(traces,exact)
            np.testing.assert_allclose(values,(w*w)@exact)

    def test_clocks_motion_and_taper(self):
        t = np.arange(11.)
        w = study.weights(t,5,[(5,0)])
        self.assertEqual(w[0,0],0.)
        self.assertEqual(w[0,5],1.)
        self.assertAlmostEqual(w[0,9], np.cos(np.pi*(.8-.65)/.7)**2)
        a = np.zeros((11,4,1,1))
        b = a.copy()
        b[[1,2,4,5,6]] = 1
        c = a.copy()
        c[3:6] = .2
        arrival,ratio,peak = study.timing(t,5,[a,a,b,c,c],[a,a,a],w)
        self.assertEqual(arrival[:3],[[4.,4.,4.],[3.,3.,None],[3.,3.,None]])
        self.assertEqual(arrival[3],[None]*3)
        self.assertEqual(ratio[0,3],0)
        np.testing.assert_allclose(peak[:4],[1,.2,.2,0])
        with self.assertRaises(ValueError):
            study.timing(t,5,[a]*5,[a]*3,w)

    def test_pinned_replay_preserves_negative_and_ineligible_results(self):
        result,box = [json.loads(gzip.decompress(p.read_bytes())) for p in (study.OUTPUT,study.BOX)]
        self.assertEqual(result["script"],study.sha(study.__file__))
        self.assertEqual(result["protocol"],study.sha(study.RULE))
        self.assertEqual(result["windows"],box["windows"])
        self.assertEqual(result["persistent"],[False,False])
        self.assertEqual(result["pre_guard_raw_matched"],[False,False])
        for r,b in zip(result["records"],box["records"],strict=True):
            self.assertEqual(r["mesh"],b["mesh"])
            self.assertEqual(r["eligible"]*2,b["summary"]["eligible"])
            self.assertEqual(r["over_5pct_positive"],{24:[2,1],28:[5,4]}[r["mesh"]])
            for j,q in enumerate(b["rows"]):
                self.assertEqual(r["status"][6*(j%18)+3*(j//18)],
                                 {True:"P",False:"F",None:"-"}[q["joint_pass"]])
            self.assertEqual(r["fixed"]["status"],"------")
            self.assertTrue(r["vacuum"]<r["arrival"][0][1]<r["guide"])
            self.assertLess(max(row[2] for row in r["moved_relative"]),.001)
            active = np.array(list(r["status"][::6]))!="-"
            moves = np.array(r["moved_relative"])[active,2]
            self.assertEqual(1-max(moves),r["retained_lower_bound"])
            self.assertGreater(r["retained_lower_bound"],.99996)
            signal = np.array(r["change"])[active]
            own,cross,raw = np.moveaxis(np.array(r["eligible_parts"]),2,0)
            study.close(own+cross,signal)
            self.assertTrue(np.all((own>0)&(raw>0)))
            for key in ("flux","cumulative"):
                a,b,d,ad,da,_ = np.asarray(r["fixed"][key]).T
                study.close(b-a,d+ad+da)
