import unittest
import numpy as np

from scripts.line_bend01 import fit


class InternalWaves(unittest.TestCase):
    def test_forward_and_reflected(self):
        x = np.arange(4,45)/16
        k = 2*np.pi/1.55
        a,d = 2.58,1.69
        waves = np.exp(1j*k*np.outer(x,[a,-a,d,-d]))
        y = waves@np.array([1,.05,.15j,.015])
        row = fit(x,y,k,a,d,a)
        self.assertTrue(row[-1])
        self.assertLess(row[1],1e-12)
        self.assertAlmostEqual(row[3],.15)
        self.assertEqual(row[4],d)
        y[1::2] *= 1j
        altered = fit(x,y,k,a,d,a)
        self.assertFalse(altered[-1])
        self.assertEqual(altered[4],d)
        with self.assertRaisesRegex(ValueError,"Dark"):
            fit(x,np.zeros_like(y),k,a,d,a)
