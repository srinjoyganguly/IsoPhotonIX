import unittest

import numpy as np

from scripts import phase_mat01 as m


class Phase(unittest.TestCase):
    def test_complex_two_plane_error(self):
        mode = np.ones((4,3,5))
        w = np.ones((3,5))
        phase = np.array([.08,-.02])
        transfer = np.array([.96,1.15])*np.exp(1j*phase)
        u = np.stack((mode,np.repeat(transfer,2)[:,None,None]*mode))
        got = m.error(u,np.ones(2),mode,w)
        np.testing.assert_allclose(got,[abs(phase),[.04,.15],abs(1-1/transfer)],rtol=0,atol=1e-14)
        np.testing.assert_allclose(m.error(u,transfer,mode,w),0.,atol=1e-14)

    def test_pulse_delay(self):
        mode = np.zeros((4,3,5))
        mode[[0,3]] = 1
        u = np.zeros((961,2,4,3,5))
        u[400,0],u[408,1] = mode,mode
        for v,d,level in m.pulses(u,mode,np.ones((3,5)),0,.64,np.array([[.65,.03]])):
            np.testing.assert_allclose(v,np.exp(.015+1.3j*np.pi),atol=1e-13,rtol=0)
            np.testing.assert_allclose(d,0,atol=1e-14)
            np.testing.assert_allclose(level,np.exp(.75),atol=1e-13,rtol=0)
