import unittest

import numpy as np

from scripts import bend01 as b


class LengthTransfer(unittest.TestCase):
    def test_splice(self):
        def profile(x,length):
            # A ramp on each rigid bend with both uniform ends flat.
            return np.clip(abs(abs(x)-4.75)-length/2,0,3)
        for m in b.MESHES:
            for offset in (0,.5):
                x = (np.arange(-11*m,11*m)+offset)/m
                for length in (1,2,3):
                    shifted = b.slide(profile(x,2),x,m,length)
                    np.testing.assert_allclose(shifted,profile(x,length),rtol=0,atol=2e-15)
        with self.assertRaises(AssertionError):
            b.slide(x,x,m,1)  # Cannot discard a varying end.
        with self.assertRaises(ValueError):
            b.translate(0,0)

    def test_modal_phase(self):
        s = np.array([[0,1],[1,0]],complex)
        delta = np.array([[.7,-.3],[.1,.1]])
        full,split = b.transfer(s,delta)
        np.testing.assert_allclose(split,[[1j*np.sin(.5),np.cos(.5)],[1,0]],atol=1e-14)
        np.testing.assert_allclose(full,split*np.exp(1j*np.array([[.2],[.1]])),atol=1e-14)
        np.testing.assert_allclose(b.transfer(full,-delta)[0],s,atol=1e-14)
        with self.assertRaisesRegex(ValueError,"Weak parity"):
            b.transfer(np.ones_like(s),delta)
        with self.assertRaises(ValueError):
            b.transfer(s,np.full_like(delta,np.nan))
        with self.assertRaises(ValueError):
            b.transfer(s,delta[:1])
