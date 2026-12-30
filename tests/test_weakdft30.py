import unittest

import numpy as np

from scripts.decimate_weak30 import power


class PairedPower(unittest.TestCase):
    def test_analytic_flux(self):
        # Two transverse polarisations, travelling either way.
        a=np.array([[1.,2.],[3.,4.]])
        e=np.array([a,2j*a,-4j*a,2*a])
        b=e*np.array([1,1,-1,-1])[:,None,None]
        w=np.array([[.1,.2],[.3,.4]])
        p=10*np.sum(w*a*a)
        fields=np.array([[e,b],[e*1j,b*1j]])
        np.testing.assert_allclose(power(fields,w),[[p,-p],[p,-p]],atol=1e-13,rtol=0)
