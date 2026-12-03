"""Independent signs, complex gauge and physical aperture for saved 3D port measurements."""
import numpy as np
import unittest

from scripts.compare_vector_step_meep import port_mode, project


def check_forward_and_backward_complex_amplitudes(case, polarization):
    y = z = np.linspace(-.45, .45, 10)
    weights = np.full((10,10), .01)
    phase = np.exp(.43j)
    fields = np.zeros((4, 10, 10), dtype=complex)
    if polarization == "TE":
        fields[0] = np.sqrt(2)
        fields[3] = np.sqrt(2)
    else:
        fields[1] = np.sqrt(2)
        fields[2] = -np.sqrt(2)
    reference = dict(y=y,z=z,weights=weights,fields=(1.76*phase*fields)[None,None])
    mode = port_mode(reference, polarization, 1.)
    assert np.allclose(mode, fields)
    forward, backward = (.2+.71j), (-.13+.25j)
    reverse = fields.copy()
    reverse[2:] *= -1
    amps = project(forward*fields + backward*reverse, mode, weights)
    np.testing.assert_allclose(amps, [forward, backward], rtol=1e-12, atol=1e-12)
    with case.assertRaisesRegex(ValueError, "quadrature"):
        port_mode(reference, polarization, 1.2)


class TestMeasuredVectorStep(unittest.TestCase):
    def test_te_signs_and_physical_quadrature(self):
        check_forward_and_backward_complex_amplitudes(self, "TE")

    def test_tm_signs_and_physical_quadrature(self):
        check_forward_and_backward_complex_amplitudes(self, "TM")
