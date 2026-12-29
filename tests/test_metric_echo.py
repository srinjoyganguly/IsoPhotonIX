"""Closed-form tests for the taper echo forecast, including an unresolved change."""
from math import pi
import unittest
from scripts.check_metric_echo import predict


class Echo(unittest.TestCase):
    def test_only_the_delayed_term_rotates(self):
        x=[.1,.1,.11,.11+.02j]
        y=[.1,.1,.08+.01j]
        r=predict(x,y,1,pi/4,True)
        self.assertTrue(r["sufficient"])
        self.assertAlmostEqual(r["residual"],0.)
        self.assertFalse(predict(x,y,1,-pi/4,True)["sufficient"])

    def test_an_early_change_is_not_hidden(self):
        r=predict([0.,.1,.1],[0.,.11,.11],1,pi/3,True)
        self.assertAlmostEqual(r["residual"],.01)
        self.assertFalse(r["sufficient"])
        self.assertFalse(predict([0.,0.],[0.,.001],0,0.,True)["sufficient"])
        self.assertTrue(predict([0.,0.],[0.,.001],0,0.,False)["sufficient"])
