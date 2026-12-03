"""Scientific sign, mesh admission and energy checks for the invariant electrostatic model."""
import importlib.util
import unittest
import numpy as np
from backend.electrostatic_solver import EPSILON_0_F_PER_M, prepare_electrostatic, solve_electrostatic


def base():
    return dict(width_um=4., height_um=2., ny=20, nz=10, bottom_V=-.2, top_V=1.3,
                background_epsilon_r=2., rectangles=[])


def region(y0,y1,z0,z1,epsilon=4.):
    return dict(y_min_um=y0,y_max_um=y1,z_min_um=z0,z_max_um=z1,epsilon_r=epsilon)


class ElectrostaticAdmission(unittest.TestCase):
    def test_reject_invalid_inputs(self):
        for name,value in (("width_um",0),("height_um",float("inf")),("top_V",-.2),("bottom_V",10**550),
                           ("ny",4.1),("nz",True),("ny",10**6),("background_epsilon_r",0),("ny",1)):
            with self.subTest(name=name,value=value),self.assertRaises(ValueError):
                prepare_electrostatic({**base(),name:value})
        for rectangles in ([region(-1,1,0,1),region(0,1,0,1)], [region(-.99,1,0,1)],
                           [region(-1,1,.2,1)], [region(-1,1,.4,.6)], [region(-2.2,1.,0,1)],
                           [region(-1,1,0,1,-1)], [region(1,-1,0,1)], [dict(epsilon_r=4)]):
            with self.subTest(rectangles=rectangles),self.assertRaises(ValueError):
                prepare_electrostatic({**base(),"rectangles":rectangles})

    def test_two_touching_same_material_are_allowed(self):
        eps,_=prepare_electrostatic({**base(),"rectangles":[region(-1,0,0,1.2),region(0,1,0,1.2)]})
        combined,_=prepare_electrostatic({**base(),"rectangles":[region(-1,1,0,1.2)]})
        np.testing.assert_array_equal(eps,combined)


@unittest.skipUnless(importlib.util.find_spec("scipy"),"Native electrostatics tests require the registered SciPy CPU environment.")
class ElectrostaticNative(unittest.TestCase):
    def test_uniform_conductor_sign_and_face_integrals(self):
        cfg=base()
        for sign in (1,-1):
            cfg["top_V"]=cfg["bottom_V"]+sign*1.5
            s,a=solve_electrostatic(cfg)
            expected=EPSILON_0_F_PER_M*2.*4./2.
            self.assertAlmostEqual(s["capacitance_F_per_m"]/expected,1.,12)
            self.assertAlmostEqual(s["capacitance_energy_F_per_m"]/expected,1.,12)
            np.testing.assert_allclose(a["Ez_V_per_m"],-sign*1.5/2e-6,rtol=1e-12)
            np.testing.assert_allclose(a["Ey_V_per_m"],0,atol=1e-7)
            self.assertAlmostEqual(s["top_charge_C_per_m"]/(-a["Dz_faces_C_per_m2"][-1].sum()*s["dy_um"]*1e-6),1.,12)
            self.assertAlmostEqual(s["bottom_charge_C_per_m"]/(a["Dz_faces_C_per_m2"][0].sum()*s["dy_um"]*1e-6),1.,12)
            self.assertEqual(np.sign(s["top_charge_C_per_m"]),sign)
            self.assertAlmostEqual(s["energy_J_per_m"]/(.5*expected*1.5**2),1.,12)
            np.testing.assert_array_equal(a["Dy_faces_C_per_m2"][:,[0,-1]],0)

    def test_laminate_displacement_and_normal_field_jump(self):
        cfg={**base(),"rectangles":[region(-2,2,0,.8,8.)]}
        s,a=solve_electrostatic(cfg)
        expected=EPSILON_0_F_PER_M*4/(.8/8+1.2/2)
        self.assertAlmostEqual(s["capacitance_F_per_m"]/expected,1.,12)
        np.testing.assert_allclose(a["Dz_faces_C_per_m2"]/a["Dz_faces_C_per_m2"][0,0],1.,rtol=1e-12)
        np.testing.assert_allclose(a["Ez_V_per_m"][4,:]/a["Ez_V_per_m"][3,:],4.,rtol=1e-12)

    def test_background_voltage_and_material_partition(self):
        cfg={**base(),"rectangles":[region(-1,0,0,1.2),region(0,1,0,1.2)]}
        s,a=solve_electrostatic(cfg)
        t,b=solve_electrostatic({**cfg,"top_V":cfg["top_V"]+3,"bottom_V":cfg["bottom_V"]+3,
                                "rectangles":[region(-1,1,0,1.2)]})
        self.assertAlmostEqual(s["capacitance_F_per_m"]/t["capacitance_F_per_m"],1.,12)
        np.testing.assert_allclose(a["potential_V"]+3,b["potential_V"],atol=1e-14)
        np.testing.assert_allclose(a["Ey_V_per_m"],b["Ey_V_per_m"],atol=1e-8)
        self.assertGreater(np.max(abs(a["Ey_V_per_m"])),1e4)

    def test_unrepresentable_energy_never_returns_nan(self):
        for high in (1e305,1e-305):
            with self.subTest(voltage=high),self.assertRaises(ValueError):
                solve_electrostatic({**base(),"bottom_V":0,"top_V":high})
