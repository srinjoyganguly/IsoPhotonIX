import unittest

import numpy as np
from scripts import refine_film_mat01 as m


class Refinement(unittest.TestCase):
    def test_crossings_preserve_reversals(self):
        steps = np.arange(77,85)
        status = m.p.crossings(steps,np.array([0,1,1,0,1,0,1,1],bool))
        self.assertEqual(status,dict(first=78,contiguous=83,reversals=[80,82]))
        self.assertIsNone(m.p.crossings(steps,steps<0)["first"])
        self.assertIsNone(m.p.crossings(steps,steps==77)["contiguous"])
        with self.assertRaises(ValueError):
            m.p.crossings(steps[::2],steps[::2]>0)

    def test_planes_in_vacuum(self):
        wave = np.linspace(.6,1.1,9)
        k = 2j*np.pi/wave
        ref = np.exp(np.array([[.3],[3.3]])*k)
        rt = m.ratios(wave,np.array([ref,ref]))
        np.testing.assert_allclose(rt[0],0,atol=1e-14)
        np.testing.assert_allclose(rt[1],np.exp(k*.224),atol=1e-14)
        front = ref[0]*(1+.2j*np.exp(2*k*(1.5-.112)))
        rt = m.ratios(wave,np.array([ref,[front,ref[1]*.8]]))
        np.testing.assert_allclose(rt[0],.2j,atol=1e-14)
        data = m.p.observable(np.array([rt,rt]))
        self.assertEqual(data.shape,(2,5,9))
        np.testing.assert_allclose(data[:,:3],np.broadcast_to(np.array([.04,.64,.32])[:,None],(2,3,9)))
