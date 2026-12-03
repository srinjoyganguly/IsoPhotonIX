"""Independent signs, complex gauge and physical aperture for saved 3D port measurements."""
import numpy as np
import pytest

from scripts.compare_vector_step_meep import port_mode, project


@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_forward_and_backward_complex_amplitudes(polarization):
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
    with pytest.raises(ValueError, match="quadrature"):
        port_mode(reference, polarization, 1.2)
