import unittest

import numpy as np

from scripts import leak_mat01 as m


class WeakHarmonic(unittest.TestCase):
    def test_exact_fields_and_disjoint_windows(self):
        # Exact m.poles() subset of offset-detail-main.json.gz, whose
        # uncompressed SHA-256 is recorded in docs/verification/offset-si30.json.gz
        # (ce41e2bb2db556838fcb1b5d88f1961e4a366e41a96c4a973b984c2438255ec7).
        # Mesh 24/32, starts 20/40/60, two estimators, two (frequency, rate)
        # pairs. Replaying the synthetic fields needs no local simulation files.
        poles = np.array([
            [[0.6418354597960635, 0.002065379660904723], [0.6721246377635464, 0.0018034652958823908]],
            [[0.6418351173006437, 0.0020703612240614414], [0.6721337337074066, 0.0017710526303808293]],
            [[0.6418313291793122, 0.0020801420669341784], [0.6721441677505873, 0.0019178980552540818]],
            [[0.6418314507013015, 0.0020775949350411065], [0.6721443852145133, 0.0018069188187500355]],
            [[0.6418339135942415, 0.0020375299221929866], [0.6721630386939528, 0.0017042960995726536]],
            [[0.6418340075585321, 0.0020421525578300896], [0.6721556699638316, 0.0017178274699609062]],
            [[0.6426569061219778, 0.0019930061959353143], [0.6731960842925394, 0.002209078073159556]],
            [[0.6426565576486585, 0.001997048373924856], [0.67322057467689, 0.0019397813782963717]],
            [[0.6426504935734976, 0.0020322964025660376], [0.6732451325410405, 0.0020988861720407734]],
            [[0.6426508420844365, 0.0020246670480653694], [0.6732447322666741, 0.0018802242869374807]],
            [[0.6426534152300702, 0.0019519665866744198], [0.6732565372787118, 0.0012734403378666136]],
            [[0.6426536219524429, 0.0019583337386153707], [0.6732520996881401, 0.001442523059890847]],
        ]).reshape(2, 3, 2, 2, 2)
        self.assertLessEqual(max(m.synthetic(poles)), 1e-10)

    def test_lone_lower_line_produces_the_whole_spurious_fixed_upper(self):
        t = np.arange(1283)/8
        lines = np.array([[.6428,.002],[.6732,-.0001]])
        source = np.exp(-lines[0,1]*t/2)*np.cos(2*np.pi*lines[0,0]*t)
        profile = np.random.default_rng(13).normal(size=(2,4,5,3))
        field = source[:,None,None,None,None]*profile
        w = np.ones((5,3))
        fixed = m.trial(field,w,60,None)[0][1]
        amplitudes,error,leak,_ = m.trial(field,w,60,lines)
        self.assertGreater(abs(fixed).max(), .01)
        self.assertLess(abs(amplitudes[1]).max(), 1e-12)
        self.assertLess(error.max(), 1e-12)
        np.testing.assert_allclose(fixed,leak,rtol=0,atol=1e-12)
        # A disturbance in 40..59.875 is excluded from the last training fit.
        field[320:480] *= 2
        repeat,errors,*_ = m.trial(field,w,60,lines)
        np.testing.assert_array_equal(repeat,amplitudes)
        np.testing.assert_allclose(errors[1],.5,rtol=0,atol=1e-12)
