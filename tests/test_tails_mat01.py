import unittest

import numpy as np

from scripts import review_tails_mat01 as m


class AperturePrediction(unittest.TestCase):
    def test_two_planes_and_signed_terms(self):
        rates = np.array([[1,4],[3,2],[2,3]],float)
        mix = np.array([[0,1],[.4,.8],[1.05,-.02]])
        ratio = np.array([[[.8,.7],[.9,.6],[.85,.75]],[[.6,.4],[.65,.5],[.72,.55]]])
        predicted = m.predict(ratio,mix,rates)
        self.assertEqual(predicted.shape,(3,2,3))
        for i,x,j in np.ndindex(predicted.shape):
            second = rates[i,x]*mix[i,x]
            first = rates[i,x]-second
            expected = first/ratio[0,j,x]+second/ratio[1,j,x]
            self.assertAlmostEqual(predicted[i,x,j],expected)

    def test_full_aperture(self):
        expected = np.arange(6).reshape(3,2)
        u = np.full((3,2),.85)
        result = m.predict(np.ones((2,3,2)),u,expected)
        np.testing.assert_allclose(result,np.repeat(expected[...,None],3,axis=2))
