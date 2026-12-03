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

class SampledResidualLocalization(unittest.TestCase):
    def test_material_partition_mirror_symmetry_and_signed_interference(self):
        from scripts.localize_upper_ring_residual import masks,diagnose,overlap,NAMES
        geom={"radius_um":3.1,"width_um":.4,"height_um":.18}
        x=np.arange(36)*.05+2.2;z=np.arange(36)*.05-.875
        east=masks(geom,x,z,"east",0);west=masks(geom,-x,z,"west",0)
        for name in NAMES:
            np.testing.assert_allclose(east[name],west[name],atol=1e-13)
        np.testing.assert_allclose(sum(east[k] for k in NAMES[:4]),np.ones((36,36)),atol=1e-13)
        self.assertAlmostEqual(np.sum(east["silicon"])*.05**2,.4*.18)
        rng=np.random.default_rng(13);base=rng.random((4,36,36))+1j*rng.random((4,36,36))
        fitted=.8*base+(.02-.05j)*base[...,::-1]
        row,delta=diagnose(base,fitted,np.array([1.,.3j]),east)
        self.assertLess(row["signed_closure"],1e-12)
        for label in ("E","H"):
            self.assertAlmostEqual(sum(row["groups"][label]["region_shares"][n] for n in NAMES[:4]),1.)
        self.assertAlmostEqual(overlap(delta,(.4-1.2j)*delta),1.)
        with self.assertRaises(ValueError):
            overlap(delta,0.*delta)
