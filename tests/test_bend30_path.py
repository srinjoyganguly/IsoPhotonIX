import unittest
import numpy as np
from scripts.bend30_path import predict


class Transfer(unittest.TestCase):
    def test_arc(self):
        wave=np.array([1.55])
        dz=.041
        x=np.array([[.6j,.8]])
        n=np.array([[2.6,2.5]])
        h=np.exp(2j*np.pi*19*dz/wave)
        columns,err=predict(x,h,n,n+dz,wave,[20,4])
        self.assertLess(err,1e-13)
        np.testing.assert_allclose(columns[0],x*np.exp(2j*np.pi*20*dz/wave))
        np.testing.assert_allclose(columns[-1],x*h)
        with self.assertRaises(ValueError):
            predict(x,-h,n,n+dz,wave,[20,4])
