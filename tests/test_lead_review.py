import unittest

import numpy as np
from scripts import review_metric_lead as lead


class LeadTests(unittest.TestCase):
    def test_changes_require_endpoint_recovery_and_local_effect(self):
        def comparison(first, ok=True):
            return dict(direct=dict(complex_return_delta_magnitude=[first]+[.005]*4,
                        weak_return=dict(amplitude_available=[ok]+[True]*4,
                                         amplitude_pass=[ok and first<=.005]+[True]*4)))
        same, different = comparison(.005), comparison(.005001)
        for new, local, expected in ((same, different, True), (different, different, False),
                                     (same, same, False), (same, comparison(.2,False), False),
                                     (comparison(0, False), different, False)):
            self.assertEqual(lead.decision(different,new,same,local)["sufficient"],expected)
        with self.assertRaises(ValueError):
            lead.decision(different,same,different,comparison(float("nan")))

    def test_complex_increment_and_clock(self):
        t = [1080.,1200.024,1320.012]
        zero = np.zeros((5,3), complex)
        x = np.tile([0., .005, .005+.01j], (5,1))
        item = lead.arrival(t, zero, x, x)["bins"][0]
        self.assertEqual(item["first_above_limit_fs"], t[-1])
        self.assertEqual(item["change_after_split"], [0.,.01])
        self.assertEqual(item["first_nonzero_guide_fs"],t[1])
        self.assertIsNone(lead.first(t,zero[0],0))
        for bad in ([1090,1090,1320], [0], [0,np.nan,5]):
            with self.assertRaises(ValueError):
                lead.first(bad,x[0],0)
