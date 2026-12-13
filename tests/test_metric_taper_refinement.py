"""Validate the one-variable grating perturbation and its blinded phase comparison."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from scripts.check_metric_taper_refinement import geometry
from scripts.finite_metric_admission import protocol
from scripts.finite_grating_metric_grid import mesh
from scripts.metric_taper_refinement import physical_grid,PROTOCOL,STUDY
from scripts.metric_physical_study import mesh_x
from scripts.run_metric_taper_refinement import arrivals, diagnostics, weak_return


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

    def test_weak_return_keeps_unresolved_phases_masked(self):
        baseline = np.array([.015, .04, .04, .04, .04])
        def result(s11):
            return {"spectrum": {"s11": {"real": s11.real.tolist(), "imag": s11.imag.tolist()},
                    "weak_return_time": {"phase_qualified": [True] * 5}},
                    "temporal_aperture_power_qualified": [True] * 5, "phase_anchor_qualified": [True] * 5}
        old = result(baseline)
        new = result(baseline * np.exp(1j * np.array([.04, .01, .12, .07, .21])))
        old["spectrum"]["weak_return_time"]["phase_qualified"][1] = False
        score = weak_return(old, new)
        self.assertEqual(score["phase_delta_rad"][:2], [None, None])
        self.assertEqual(score["phase_pass"], [False, False, False, True, False])
        self.assertEqual(score["amplitude_pass"], [True, True, True, True, False])

    def test_short_trace_cannot_report_a_late_return(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.npz"
            np.savez(path, energy_history=[[0, 8, 3]], energy_time_fs=[0, 1, 2])
            trace = {"real": [[0]*5, [1]*5, [4]*5], "imag": [[0]*5]*3}
            row = {"native": {"device": {"window_fs": [360., 480., 600.]}},
                   "spectrum": {"guide_history": trace, "return_history": trace}}
            actual = arrivals(row, path)
            self.assertEqual(actual["guide_window_fs"], [480., 600.])
            self.assertIsNone(actual["late_return_window_fs"])
            self.assertIsNone(actual["late_to_quiet_ratio"])

    def test_published_axial_comparison_from_complex_coefficients(self):
        import hashlib
        import json

        def read(name):
            return json.loads((PROTOCOL.parent / f"finite-fiber-{name}.json").read_bytes())

        old, new = read("metric-tidy3d-20nm"), read("taper-axial")
        registered = json.loads(PROTOCOL.read_bytes())
        self.assertEqual(new["protocol_sha256"], hashlib.sha256(PROTOCOL.read_bytes()).hexdigest())
        for key in ("vendor_guide_power", "receiver_sha256", "commercial_reference_sha256"):
            self.assertEqual(old[key], new[key])
        self.assertEqual(new["wavelength_nm"], registered["wavelength_nm"])

        def coeff(row, name):
            return np.array(row[name]["real"]) + 1j * np.array(row[name]["imag"])

        guide = coeff(new, "s21")
        phase = np.angle(guide / coeff(old, "s21"))
        delta = phase - registered["predicted_guide_phase_principal_rad"]
        error = (delta + np.pi) % (2 * np.pi) - np.pi

        def compare(key, data):
            np.testing.assert_allclose(new[key], data, rtol=0, atol=1e-11, err_msg=key)

        compare("native_guide_power", abs(guide)**2)
        compare("vendor_signed_power_error_pp", 100 * (abs(guide)**2 - old["vendor_guide_power"]))
        compare("phase_change_rad", phase)
        compare("measured_minus_model_principal_rad", error)
        compare("native_complex_return_change_magnitude", abs(coeff(new, "s11") - coeff(old, "s11")))
        mask = new["phase_eligible"]
        if not any(mask):
            self.assertFalse(new["axial_dispersion_attribution_qualified"])
            self.assertIsNone(new["model_RMS_residual_rad"])
            return

        def rms(a):
            return float(np.sqrt(np.mean(a[mask]**2)))

        compare("model_RMS_residual_rad", rms(error))
        compare("zero_prediction_RMS_residual_rad", rms(phase))
        self.assertEqual(new["axial_dispersion_attribution_qualified"],
                         sum(abs(error[mask]) <= .35) >= 4 and rms(error) < rms(phase) / 2)
