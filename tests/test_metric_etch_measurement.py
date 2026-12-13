"""Analytic controls for the grating receiver and independent acceptance masks."""
import unittest

import numpy as np

from scripts.metric_etch_receiver import centers, project, remap
from scripts.qualify_finite_metric import as_complex
from scripts.reduce_metric_etch import compare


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
                                      weak_return_time=dict(phase_qualified=[True]*5)),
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
