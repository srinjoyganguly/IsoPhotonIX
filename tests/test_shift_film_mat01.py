import unittest

import numpy as np
from scripts import shift_film_mat01 as m


class Translation(unittest.TestCase):
    def test_vacuum(self):
        film = dict(epsilon_inf=1.,poles=[])
        for offset in m.PLACEMENT:
            r,t = m.amplitudes(.8,film,441,offset)
            self.assertAlmostEqual(abs(r),0.,places=11)
            self.assertAlmostEqual(abs(t-np.exp(2j*np.pi*.224/.8)),0.,places=11)

    def test_fraction_and_whole_step(self):
        film = dict(epsilon_inf=4.,poles=[])
        x = .794
        grid = 441
        k = 2*np.pi/x
        step = 2*np.arcsin(2*np.sin(k/(4*grid)))
        for offset in m.PLACEMENT:
            r,t = m.amplitudes(x,film,grid,offset)
            shifted,p = m.amplitudes(x,film,grid,offset+1)
            self.assertAlmostEqual(abs(r)**2+abs(t)**2,1.,places=11)
            self.assertAlmostEqual(abs(t-p),0.,places=11)
            self.assertAlmostEqual(abs(shifted/r-np.exp(2j*(step-k/grid))),0.,places=11)
