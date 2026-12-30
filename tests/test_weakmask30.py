import unittest

import numpy as np

from scripts.contrast_weak30 import manual


class Leapfrog(unittest.TestCase):
    def test_staggered_harmonic(self):
        a=np.array([[1j,2,-3j,-1.],[1.,2j,3j,4.]])
        t=np.arange(1,81)/80
        x=a*np.exp((-2j*np.pi/1.55)*t[:,None,None])
        x[:,:,2:]*=np.exp(1j*np.pi/(80*1.55))
        np.testing.assert_allclose(manual(x),a/np.sqrt(2*np.pi),atol=1e-14,rtol=0)
