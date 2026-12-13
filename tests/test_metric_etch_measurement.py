"""Analytic controls for the grating receiver and independent acceptance masks."""
import unittest

import numpy as np

from scripts.metric_etch_receiver import centers, incident_difference, longitudinal, project, remap
from scripts.metric_etch_refinement import DT
from scripts.qualify_finite_metric import as_complex
from scripts.reduce_metric_etch import compare, projection_masks, verify_schedule


class EtchMeasurement(unittest.TestCase):
    def test_linear_sample_transfer_and_forbidden_extrapolation(self):
        source = np.array([0., .1, .12, .14, .16, .2, .3])
        target = np.array([0., .1, .11, .17, .2, .3])
        field = lambda z: (2-3j)*centers(z) + 1j
        np.testing.assert_allclose(remap(field(source), source, target), field(target), atol=1.e-13)
        with self.assertRaises(ValueError):
            remap(field(source), source, target / 2)

    def test_signed_unit_power_limit_on_nonuniform_grid(self):
        edges = np.array([0., .03, .12, .4, .7, 1.])
        inc = np.zeros((5,6,5,5),dtype=complex)
        inc[:,1] = inc[:,3] = 1
        mode = np.zeros((2,5,3,5,5),dtype=complex)
        mode[0,:,1] = mode[1,:,2] = 1
        guide = np.zeros((3,5,6,5,5),dtype=complex)
        factor = -.4 + .3j
        guide[:,:,1], guide[:,:,5] = factor, -factor
        plane = dict(incident=inc,top=(edges,edges),y=edges,z=edges,mode=mode,gauge=np.ones(5))
        np.testing.assert_allclose(project(plane,plane,guide),factor,atol=1e-13)
        guide[:,:,5] *= -1
        np.testing.assert_allclose(project(plane,plane,guide),0,atol=1e-13)

    def test_phase_wrap_and_weak_reflection_limits(self):
        def record(guide, returned):
            return dict(spectrum=dict(s21=as_complex(guide),s11=as_complex(returned),
                                      weak_return_time=dict(phase_qualified=[True]*5, amplitude_qualified=[True]*5)),
                        temporal_aperture_power_qualified=[True,False,True,True,True],
                        guide_time_phase_qualified=[True]*5,phase_anchor_qualified=[True]*5)
        a = np.full(5, .3*np.exp(1j*(np.pi-.04)))
        r = np.array([.01,.1,.1,.2,.1])
        b = a*np.exp(1j*np.array([.08,.08,.13,.09,.09]))
        b[3] *= .8
        result = compare(record(a,r),record(b,r+.003))
        self.assertEqual(result["phase_pass"],[True,False,False,True,True])
        self.assertEqual(result["power_pass"],[True,False,True,False,True])
        self.assertEqual(result["weak_return"]["phase_available"],[False,False,True,True,True])
        left, right = record(a,r), record(b,r+.003)
        left["phase_anchor_qualified"][2] = False
        right["spectrum"]["weak_return_time"]["amplitude_qualified"][3] = False
        gate = compare(left,right)["weak_return"]
        self.assertEqual(gate["amplitude_pass"],[True,False,False,False,True])
        self.assertEqual(gate["phase_delta_rad"][:4],[None]*4)

    def test_projection_requires_same_wavelength_across_three_receivers(self):
        arms = [dict(power_pass=[True]*5, phase_pass=[True]*5,
                     vendor_pass=[False]*5, weak_return={"amplitude_pass":[False]*5}) for _ in range(3)]
        for row, power, phase in zip(arms, (2, 0, 3), (3, 1, 0), strict=True):
            row["power_pass"][power] = False
            row["phase_pass"][phase] = False
        result = projection_masks(*arms)
        self.assertEqual(result["power_pass"], [False, True, False, False, True])
        self.assertEqual(result["phase_pass"], [False, False, True, False, True])
        self.assertEqual(result["joint_pass"], [False, False, False, False, True])
        arms[1]["power_pass"].pop()
        with self.assertRaises(ValueError):
            projection_masks(*arms)

    def test_longitudinal_complex_change_survives_unity_overlap(self):
        edges = np.linspace(0.,1.,6)
        def sample(launch, scale):
            incident = np.zeros((5,6,5,5),complex)
            incident[:,1] = incident[:,3] = launch
            field = np.zeros((3,5,6,5,5),complex)
            field[:,:,0] = launch*scale
            return dict(fields=field,incident=incident,top=(edges,edges),z=edges,
                        gauge=np.full(5,launch/abs(launch)))
        weight = np.full((5,5),1/25)
        target = sample(1,1)
        for factor in (1.,1j,2.):
            fidelity,delta = longitudinal(sample(2j,factor),target,weight)
            np.testing.assert_allclose(fidelity[0],1.)
            np.testing.assert_allclose(delta[0],abs(factor-1),atol=1.e-14)
            self.assertEqual(fidelity[1], [None]*5)
            self.assertEqual(delta[1], [None]*5)

    def test_registered_clock_rejects_shifted_step_and_grid(self):
        ends = [10001, 13334, 16667]
        def measured(n):
            return dict(steps=n, dt_seconds=DT, simulated_time_fs=n*DT*1e15, grid_shape=[2,3,4],
                        cells=24, device="cuda:0", platform="gpu")
        windows = [dict(start=i,end=j,performance=measured(j-i)) for i,j in zip([0]+ends[:-1],ends,strict=True)]
        receipt = dict(native_index_windows=ends.copy(),window_fs=[t*DT*1e15 for t in ends],half_y_shape=[2,3,4],
                       actual_execution_device="cuda:0",performance=dict(**measured(ends[-1]),measured_windows=windows))
        verify_schedule(receipt,"reference")
        for row,key in ((windows[0],"end"),(windows[1]["performance"],"cells"),(receipt["performance"],"dt_seconds"),
                        (receipt["performance"],"simulated_time_fs"),(receipt["native_index_windows"],1)):
            value = row[key]
            row[key] += 1
            with self.assertRaises(ValueError):
                verify_schedule(receipt,"reference")
            row[key] = value

    def test_raw_pulse_sum_scales_with_count_not_integrated_power(self):
        edges = np.linspace(0., 1., 6)
        def pulse(stride):
            incident = np.zeros((5,6,5,5),complex)
            incident[:,1] = incident[:,3] = 1/stride
            return dict(incident=incident,top=(edges,edges),dt=stride,gauge=np.ones(5))
        result = incident_difference(pulse(2.),pulse(1.))
        for key in ("raw_dft_relative_l2","integrated_power_ratio"):
            np.testing.assert_allclose(result[key],1.)
        for key in ("integrated_relative_l2","calibrated_relative_l2"):
            np.testing.assert_allclose(result[key],0.,atol=1.e-13)

    def test_published_receipt_from_native_complex_coefficients(self):
        from scripts.check_metric_etch import AXIAL_RECEIPT, PROTOCOL, read, sha
        record = read(PROTOCOL.with_name("finite-fiber-etch-z.json"))
        self.assertEqual(record["protocol_sha256"], sha(PROTOCOL))
        self.assertEqual(record["axial_receipt_sha256"], sha(AXIAL_RECEIPT))
        self.assertEqual(record["projection_robust"], projection_masks(
            record["etch_only"], record["control_basis"], record["refined_basis"]))

        def samples(name, channel):
            x = record[name][channel]
            return np.array(x["real"]) + 1j*np.array(x["imag"])

        a, b = (samples(side,"s21") for side in ("control","refined"))
        row = record["etch_only"]
        np.testing.assert_allclose(row["guide_phase_delta_rad"], np.angle(b/a), atol=1e-12)
        np.testing.assert_allclose(row["power_delta_pp"], 100*(abs(b)**2-abs(a)**2), atol=1e-12)
        change = samples("refined","s11") - samples("control","s11")
        np.testing.assert_allclose(row["complex_return_delta_magnitude"], abs(change), atol=1e-12)
        for side, field in (("control",a),("refined",b)):
            result = record[side]
            error = 100*(abs(field)**2 - record["vendor_power"])
            np.testing.assert_allclose(result["vendor_error_pp"], error, atol=1e-12)
            self.assertEqual(result["vendor_pass"], ((abs(error)<=2) & result["time_aperture_pass"]).tolist())
