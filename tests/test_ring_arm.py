import unittest

import numpy as np

from scripts import reduce_ring_arm as study

run = study.run


class ArmStudy(unittest.TestCase):
    def grids(self):
        for m,shape,port,pml,half,ng in ((24,[284,262,84],[49,23,20],16,22,4.625129),
                                         (28,[332,306,96],[58,27,23],18,25,4.543714)):
            yield dict(shape=shape,ports=[port],pml=pml,half_ap=half,resolution=m,bus_y_um=3.6,
                       radius_um=3.1,ring_x_shift_cells=.5,vertical_center_shift_cells=.5),ng

    def test_displaced_absorber_and_registered_grid(self):
        for base,ng in self.grids():
            s=base["shape"][1]//2
            m=base["resolution"]
            short=run.receivers(base,"open")["xyz_grid"]
            long=run.receivers(base,"long-open")["xyz_grid"]
            np.testing.assert_array_equal(short[:13],long[:13])
            np.testing.assert_array_equal(short[-1],long[-1])
            self.assertAlmostEqual(long[13,0,0,1]-short[11,0,0,1],.75*m)
            np.testing.assert_allclose(long[9:13:2,:,:,0],long[9,:,:,0][None].repeat(2,axis=0))
            for role,grid in (("open",short),("long-open",long)):
                g=dict(run.geometry(base,role),seam_index=s)
                self.assertAlmostEqual(g["shape"][1]-g["pml"]-grid[-2,0,0,1],m/4)
                for i in (0,3,6):
                    mask=study.original.gate_mask(study.guard(g,grid[i:i+3],ng))
                    omitted=[j for j,v in enumerate(mask) if not v]
                    self.assertEqual(omitted,[8] if m==28 and role=="open" and i<6 else [])

    def test_uniform_padding_only(self):
        a=np.arange(24).reshape(2,2,3,2)
        with self.assertRaises(ValueError):
            run.extend(a,3)
        a[:,:,-1]=a[:,:,-2]
        b=run.extend(a,3)
        np.testing.assert_array_equal(b[:,:,:3],a)
        np.testing.assert_array_equal(b[:,:,-1],a[:,:,-1])

    def test_both_signed_travelling_waves_and_bad_holdout(self):
        dx=.5
        for sign in (0,1):
            mode=np.zeros((4,2,2))
            mode[0]=1
            mode[3]=1
            dual=study.fit.weights(mode,dx)
            mode[3]*=1-2*sign
            angles=np.deg2rad([-2,0,2])
            fields=np.exp((1-2*sign)*24j*angles)[:,None,None,None]*mode
            result=study.triplet(fields,dual,dx,sign)
            self.assertTrue(result["orders"][1]["check"])
            self.assertFalse(study.triplet(fields,dual,dx,1-sign)["passed"])
            fields[1]*=2
            self.assertFalse(study.triplet(fields,dual,dx,sign)["passed"])


class Direction(unittest.TestCase):
    def test_one_way_and_known_weak_reverse(self):
        from scripts import check_ring_direction as check
        mode=np.zeros((4,2,3))
        mode[[0,3]]=1
        dx=.25
        basis,dual=check.pair(mode,dx)
        cases=check.analytic(basis,dual,dx)
        self.assertEqual(len(cases),9)
        self.assertTrue(all(row["transport_pass"] for row in cases))
        for row in cases[:3]:
            if row["order"]!=24:
                self.assertGreater(row["scalar_reverse_power"],.001)
            else:
                self.assertLess(abs(row["scalar_reverse_power"]),1e-25)
        self.assertAlmostEqual(cases[4]["transport_reverse_power"],-1e-6)
        with self.assertRaises(ValueError):
            check.transport(np.zeros((3,*mode.shape)),24,basis,dual)

    def test_central_field_is_held_out(self):
        from scripts import check_ring_direction as check
        mode=np.zeros((4,2,3))
        mode[[0,3]]=1
        basis,dual=check.pair(mode,.25)
        f=np.exp(24j*check.DELTA*np.array([-1.,0.,1.]))[:,None,None,None]*basis[0]
        self.assertTrue(check.compare(f,24,basis,dual,.25,0)["passed"])
        f[1]*=1j
        self.assertFalse(check.compare(f,24,basis,dual,.25,0)["passed"])
