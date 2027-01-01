import unittest

import numpy as np
from scripts import splice_bend01 as s


class CentralStraight(unittest.TestCase):
    def test_reversible(self):
        m = 20
        x = np.arange(-220,221)/m
        v = np.ones((len(x),2))
        v[np.abs(x)==.1,1] = np.nextafter(1.,0.)
        with self.assertRaises(AssertionError):
            s.standard(v,x,m,3)
        with s.splice(m,3):
            shifted = s.b.slide(v,x,m,3)
            self.assertEqual(len(np.unique(shifted)),2)
            v[np.abs(x)==.1] = .5
            with self.assertRaises(ValueError):
                s.b.slide(v,x,m,3)
        self.assertIs(s.b.slide,s.standard)
