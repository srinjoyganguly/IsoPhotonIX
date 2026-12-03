import unittest
import numpy as np
from scripts.qualify_ring_loaded_paths import observation,summarize

class ActualTangentContributions(unittest.TestCase):
    def test_paths_preserve_coherent_cancellation_and_fixed_input(self):
        a=np.array([1+0.3j,.2-.1j])
        u=np.array([[.02+.01j,-.9-.01j],[-.92+.01j,.025j]])
        bare=np.array([[.01,.99j],[.95j,.005]])
        b=u@a
        core=observation(u,a,b,0,bare)
        pred=complex(*core["same_cut"])+complex(*core["opposite_cut"])
        self.assertAlmostEqual(abs(pred)**2,core["power_same"]+core["power_opposite"]+core["interference"])
        self.assertAlmostEqual(pred,complex(*core["fixed_input"]["bare"])+complex(*core["fixed_input"]["change"]))
        self.assertTrue(core["weaker_than_same_site_incoming"])
        rows={f"({c}, {w})/{m}":core for c in [0,4] for w in [0,1,2] for m in ["power_form","positive_joint"]}
        good=summarize(rows,True,True,.005,True,.005)
        self.assertEqual(good["classification"],"opposite-cut propagation")
        self.assertTrue(good["fixed_input_change_resolved"])
        self.assertFalse(summarize(rows,True,False,.005,True,.005)["eligible"])
        self.assertEqual(summarize(rows,True,True,1.,True,1.)["classification"],"unresolved")
        self.assertFalse(summarize({},True,True,.005,True,.005)["eligible"])

    def test_phase_rotations_leave_power_and_dominance_unchanged(self):
        a=np.array([1+.1j,.3-.2j]);u=np.array([[.03j,.8j],[-.8j,.02]])
        b=u@a;f=np.exp(1j*np.array([1.2,-.3]));r=np.exp(1j*np.array([.9,-.7]))
        aa=a/f;new=(u*f)/r[:,None]
        for i in (0,1):
            original=observation(u,a,b,i)
            rotated=observation(new,aa,b/r,i)
            for key in ("power_same","power_opposite","interference","measured_power","prediction_error"):
                self.assertAlmostEqual(original[key],rotated[key])
        self.assertFalse(observation(u,np.zeros(2),b,0)["usable"])
