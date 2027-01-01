import unittest

import numpy as np

from scripts import review_even_film_mat01 as check


class ExWindow(unittest.TestCase):
    def test_terminal_phase_from_a_nonsinusoidal_sequence(self):
        field = np.random.default_rng(4096).normal(size=101)
        field[:2] = 0
        samples = len(field)-2
        centered = field[2:] + field[:-2] - field[1:-1]
        for r in (16, 64, 320):
            for freq in (.73, .97, 1.26):
                phase = np.exp(1j*np.pi*freq*np.arange(1,samples+1)/r)
                weights = phase/(2*r*np.sqrt(2*np.pi))
                direct = weights@field[1:-1]
                raw = weights@centered
                term = check.endpoint(r, samples, freq, *field[-2:])
                self.assertGreater(abs(term), 1e-7)
                self.assertAlmostEqual(raw, direct*check.factor(freq,r)+term, delta=1e-14)

    def test_vacuum_continuity(self):
        for wave in (.73, .88, 1.55):
            rt = check.continuum(wave, dict(epsilon_inf=1., poles=[]))
            self.assertAlmostEqual(rt[0], 0, delta=1e-14)
            self.assertAlmostEqual(rt[1], np.exp(2j*np.pi*.224/wave), delta=1e-14)
