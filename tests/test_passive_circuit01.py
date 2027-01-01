import unittest
import numpy as np
from scripts import passive_circuit01 as p


class PassiveSensitivity(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(p.disk(0j,1),(0j,0.))
        with self.assertRaises(ValueError):
            p.disk(.5j,.76)
        c,r = p.disk(.1j,.85)
        for f in (.9,1,1.1):
            a = [[.1j,np.sqrt(.85)],[np.sqrt(.85),c-r*f]]
            self.assertEqual(np.linalg.norm(a,2)<=1+1e-12,f<=1)
        self.assertFalse(p.safe(np.array(.14),np.array(.18),.002))
        self.assertTrue(p.safe(np.array(.96),np.array(.99),.001,True))

    def test_controls(self):
        a = p.run()
        self.assertEqual(a["bound 1"],[84,33,84])
        self.assertEqual(a["bound 0.5"],[84]*3)
        for k,v in a.items():
            if "-100-" in k:
                self.assertEqual(v[::2],[84]*2)
                self.assertTrue(55<=v[1]<=60)
            elif k!="bound 1":
                self.assertEqual(v,[84]*3)
