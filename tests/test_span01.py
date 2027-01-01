from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("scipy"), "native reduction uses SciPy")
class BeamSupport(unittest.TestCase):
    def test_lateral_changes_only_exterior(self):
        import numpy as np
        from scripts import span01 as grid
        from scripts.finite_grating_metric_grid import mesh
        _,y,_=mesh(20,"tidy3d")
        new=grid.lateral(y)
        self.assertEqual(len(new),281)
        self.assertEqual(np.argmin(abs(new-10.8)),272)
        np.testing.assert_array_equal(new[48:-48],y)
        with self.assertRaises(ValueError):
            grid.lateral(y[::-1])

    def test_phase_and_profile_controls(self):
        from scripts.span01_wide import proof
        from scripts.calibrate_finite_grating import sampled_gaussian_fields
        import numpy as np
        x=np.arange(750)*.028-7
        y=(np.arange(264)-131.5)*.08
        e,h=sampled_gaussian_fields(x,y,3.6,5.4,14.5)
        delay=np.zeros((2,3,750,132,1))
        self.assertLess(proof(x,y,e,h,delay)["sheet_error"],1.e-6)
        delay[0,0,0,1,0]=.1
        self.assertRaises(ValueError,proof,x,y,e,h,delay)
        self.assertRaises(ValueError,proof,x,y,-e,h,delay*0)

    def test_gain_removed_from_powers_once(self):
        from scripts.review_span01 import forecast
        row=dict(incident_power=[1.,1.,1.],power=[.4,.4,.4],
                 temporal_aperture_power_qualified=[True,True,False])
        new=dict(row,incident_power=[.5,.5,.5],power=[.2,.25,.2])
        r=forecast(row,new,.5)
        self.assertEqual(r["power_pass"],[True,False,False])
        self.assertEqual(r["incident_pass"],[True,True,False])
        self.assertEqual(r["predicted"],[.2,.2,.2])
        self.assertRaises(ValueError,forecast,row,new,0)

    def test_shared_nodes_and_wrong_coordinates(self):
        import numpy as np
        from scripts.review_span01 import restrict
        edges=np.arange(9)
        pair={"device":(None,dict(upper=np.arange(8).reshape(1,8,1),upper_y_edges_um=edges))}
        data=restrict(pair,edges[2:-2])["device"][1]
        np.testing.assert_array_equal(data["upper"].ravel(),[2,3,4,5])
        self.assertRaises(AssertionError,restrict,pair,edges[3:-1])
        self.assertRaises(ValueError,restrict,pair,edges[2:-1])

    def test_worker_checks_native_setup_before_evolution(self):
        from unittest.mock import patch
        from scripts import span01,span01_wide
        from scripts import run_span01 as driver
        for engine,wrong in ((span01,span01_wide),(span01_wide,span01)):
            receipt={"physical_study":engine.STUDY}
            coords=object()
            with patch.object(driver,"check_native",side_effect=ValueError("wrong grid")) as validate:
                with self.assertRaisesRegex(ValueError,"wrong grid"):
                    engine.check_native("root",receipt,coords)
                validate.assert_called_once_with("root",receipt,coords,host=False)
                with self.assertRaisesRegex(ValueError,"Expected"):
                    wrong.check_native("root",receipt,coords)
                self.assertEqual(validate.call_count,1)
