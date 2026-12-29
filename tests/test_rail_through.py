"""Analytic connector checks only. No multiport field calculation."""
import unittest

import numpy as np

from scripts.verify_rail_through import connector, sweep


class Through(unittest.TestCase):
    def test_count_full_turns_in_both_directions(self):
        waves = [1.5375,1.55,1.5525]
        n = [2.56,2.55,2.547]
        line = connector(waves,n,"Test ideal through")
        _, _, phase = sweep(line)
        self.assertGreater(phase.min(),30*2*np.pi)
        for direction in phase.T:
            np.testing.assert_allclose(direction,2*np.pi*19*np.array(n)/waves,atol=1e-10,rtol=0)

    def test_block_alias_and_reflection(self):
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            sweep(connector([.5,.6,.7],[3.]*3,"Alias"))
        model = connector([1.5,1.6,1.7],[2.5]*3,"Reflector")
        model["models"]["ideal"]["s_real"][0][1][1] = .01
        with self.assertRaisesRegex(ValueError,"qualification"):
            sweep(model)
