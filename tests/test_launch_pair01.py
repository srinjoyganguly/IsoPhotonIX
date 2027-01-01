from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("numpy"),"numerical controls require NumPy")
class PairedBeam(unittest.TestCase):
    def test_signed_row_and_phases(self):
        from scripts.launch_pair01 import disk
        import numpy as np

        a=np.array([[1.,.6],[0.,.8j],[0.,0.]])
        b=np.array([.3j,.4,0.])@a
        t=np.array([.24,.32j,np.sqrt(.84)])
        x=disk(a,b,t)
        self.assertAlmostEqual(x["norm2"],.25)
        self.assertAlmostEqual(x["center"][0],0.)
        self.assertAlmostEqual(x["center"][1],.2)
        self.assertAlmostEqual(x["radius"],np.sqrt(.84*.75))
        self.assertEqual(x["power"][0],0.)
        for phase in (np.exp(1j*np.array([.8,1.4])),np.array([-1,1])):
            y=disk(a*phase,b*phase,t)
            np.testing.assert_allclose(x["center"],y["center"],atol=1e-13)
            np.testing.assert_allclose(x["power"],y["power"],atol=1e-13)
        self.assertNotAlmostEqual(x["norm2"],disk(a,b*np.array([-1,1]),t)["norm2"])

    def test_in_span_is_exact_and_singular_or_active_throws(self):
        from scripts.launch_pair01 import disk
        import numpy as np
        a=np.eye(3)[:,:2]
        measured=np.array([.3,.4])
        t=np.array([.6,.8,0])
        np.testing.assert_allclose(disk(a,measured,t)["power"],[.25,.25])
        for bad in (a[:,[0,0]],np.full((3,2),np.nan)):
            with self.assertRaises(ValueError):
                disk(bad,measured,t)
        with self.assertRaises(ValueError):
            disk(a,np.array([.9,-.8]),t)

    def test_direct_flux_and_direction(self):
        from scripts.launch_pair01 import projection
        import numpy as np
        field=np.zeros((6,6,10),complex)
        field[1]=field[3]=1j
        x,p=projection(field,1.55,.04,False)
        self.assertAlmostEqual(p,.5*6*10*.04**2)
        self.assertAlmostEqual(np.linalg.norm(x),1.)
        field[3]*=-1
        self.assertRaises(ValueError,projection,field,1.55,.04,False)

    def test_limits_include_boundary_and_whole_interval(self):
        from scripts.launch_pair01 import targets
        self.assertEqual(targets([.48,.52],.5),[False]*4)
        self.assertEqual(targets([.52,.53],.5),[True,False,False,True])
        self.assertEqual(targets([.56,.57],.5),[True]*4)
