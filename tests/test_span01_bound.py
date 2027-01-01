from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("numpy"),"numerical controls require NumPy")
class Transmission(unittest.TestCase):
    def test_per_coefficient_perturbation(self):
        import numpy as np
        from scripts.span01_bound import bound, EPS
        # Orthogonal columns and an in-span target attain the perturbed floor.
        x,y,z = np.eye(3, dtype=complex)
        t = .6*x + .8j*y
        h = np.array([.35, -.26j, 0.])
        b = h[:2] + EPS*np.array([1.,-1j])
        for phases in (np.ones(2), np.exp(1j*np.array([1.,-2.]))):
            v = bound([x*phases[0],y*phases[1],t], b*phases, .07)
            self.assertAlmostEqual(v["slope"],1.4)
            self.assertAlmostEqual(v["floor"],abs(h@t)**2)
            self.assertEqual(v["above"],[True, True])
        self.assertEqual(bound([x,y,z], b, .07)["floor"],0)
        for bad in (np.array([1.,0.]), np.array([np.nan,0.])):
            with self.assertRaises(ValueError):
                bound([x,y,t], bad, .1)
        with self.assertRaises(ValueError):
            bound([x,1j*x,t], b, .1)
