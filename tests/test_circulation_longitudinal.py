"""Independent phase-only direction recovery, aliases and out-of-basis holdouts."""
import unittest
import numpy as np
from scripts.check_ring_circulation_longitudinal import fit_outer,GROUPS
from scripts.loaded_ring_direction_analysis import norm_flux


def state(sign):
    y=np.array([-.25,0,.25]);x,z=np.meshgrid(np.linspace(-.6,.6,17),np.linspace(-.4,.4,13),indexing='ij')
    e=np.exp(-5*x*x-8*z*z);v=np.array([e,(.18j+.1*x)*e,(.18j+.1*x)*e*sign*1.9,-e*sign*1.9])
    return np.exp(1j*sign*y*7.3)[:,None,None,None]*v/np.sqrt(abs(norm_flux(v)))


class LongitudinalTests(unittest.TestCase):
    def test_mixed_phased_and_unidirectional_signs(self):
        f,b=state(1),state(-1);u=.3-.4j;target=f+u*b
        for g in GROUPS:
            mix=fit_outer(target,f*np.exp(.4j),b*np.exp(-.9j),g,1)
            self.assertLess(mix['heldout_full_field_RMS'],1e-13)
            self.assertAlmostEqual(mix['opposing_share'],abs(u)**2/(1+abs(u)**2))
            for target,idx in ((f,1),(b,0)):
                self.assertLess(fit_outer(target,f,b,g,idx)['opposing_share'],1e-25)
            target=f+u*b

    def test_aliased_planes_make_electric_only_inversion_singular(self):
        f,b=state(1),state(-1)
        for i in (0,2):
            f[i]=f[1];b[i]=b[1]
        self.assertFalse(fit_outer(f,f,b,'electric',1)['usable'])
        self.assertFalse(fit_outer(f,f,b,'magnetic',1)['usable'])
        self.assertTrue(fit_outer(f,f,b,'joint',1)['usable'])

    def test_middle_plane_does_not_calibrate_fit(self):
        f,b=state(1),state(-1);bad=f.copy();bad[1,1]+=5j
        for g in GROUPS:
            check=fit_outer(bad,f,b,g,1)
            self.assertLess(check['opposing_share'],1e-24)
            self.assertGreater(check['heldout_full_field_RMS'],.17)
