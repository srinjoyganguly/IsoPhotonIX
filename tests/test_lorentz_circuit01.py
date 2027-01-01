import unittest
import numpy as np
from scripts import cross_circuit01 as x


class Reciprocity(unittest.TestCase):
    def test_real_native_weights_and_complex_phases(self):
        for m in (16,20,24):
            ix = x.l.permutation(m)
            a = np.arange(6*len(ix)).reshape(2,-1,3)*1e-5
            u = a*(1+2j)
            v = x.mirror(u,m)
            self.assertEqual(v[0,0,0],-u[0,(2*m+1)*(5*m//4-2),0])
            self.assertEqual(v[1,-1,0],u[1,-1-(2*m+1)*2,0])
            np.testing.assert_array_equal(x.mirror(v,m),u)
            np.testing.assert_array_equal(x.mirror(u[:,ix],m),v[:,ix])
            z = x.l.reflected(u,v[:,ix])
            np.testing.assert_allclose(x.l.reflected(1j*v,u[:,ix]),1j*z,rtol=1e-10,atol=1e-11)
            self.assertGreater(np.max(abs(z)),1)
        with self.assertRaises(ValueError):
            x.l.reflected(v,u[:,:-1])
