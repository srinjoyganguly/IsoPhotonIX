"""Validate the one-variable grating perturbation and its blinded phase comparison."""
import unittest
import numpy as np

from scripts.check_metric_taper_refinement import geometry
from scripts.finite_metric_admission import protocol
from scripts.finite_grating_metric_grid import mesh
from scripts.metric_taper_refinement import physical_grid,PROTOCOL,STUDY
from scripts.metric_physical_study import mesh_x
from scripts.run_metric_taper_refinement import diagnostics


class InteriorTaper(unittest.TestCase):
    def test_preserves_source_geometry_and_40nm_admission_baseline(self):
        r=geometry()
        self.assertEqual(r["additional_x_cells"],508)
        self.assertLess(max(abs(v) for v in r["fine_minus_original_area_um2"]),1.e-11)
        self.assertEqual(protocol("tidy3d",STUDY),PROTOCOL)
        with self.assertRaises(ValueError):protocol("lumerical",STUDY)
        x,_,_=mesh(40)
        np.testing.assert_array_equal(mesh_x(x,{},40,STUDY),x)
        edges,_,_=mesh(20);axis=physical_grid(edges)
        np.testing.assert_array_equal(axis[axis>-9.4],edges[edges>-9.4])

    def test_attribution_and_agreement_are_independent(self):
        reference=np.array([.2+.1j]*5);phase=np.array([.03,1.1,2.3,-2.9,-1.9])
        def case(s21):
            complex_row=lambda v:{"real":v.real.tolist(),"imag":v.imag.tolist()}
            return {"spectrum":{"s11":complex_row(.1*s21),"s21":complex_row(s21)},
                    "phase_anchor_qualified":[True]*5,"guide_time_phase_qualified":[True]*5,
                    "native_power":(abs(s21)**2).tolist(),"temporal_aperture_power_qualified":[True]*5}
        original=case(reference);measured=case(reference*np.exp(1j*(phase+.03)))
        r=diagnostics(original,measured,phase)
        self.assertTrue(r["axial_dispersion_attribution_qualified"])
        self.assertEqual(sum(r["native_guide_phase_spatial_gate"]),1)
        self.assertFalse(diagnostics(original,measured,np.zeros(5))["axial_dispersion_attribution_qualified"])
        measured["guide_time_phase_qualified"]=[False,False,True,True,True]
        self.assertFalse(diagnostics(original,measured,phase)["axial_dispersion_attribution_qualified"])
