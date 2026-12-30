"""Historical west-plane decisions require the entire acquisition ledger."""
import unittest
import numpy as np

from scripts import audit_ring_slots as audit


class SlotAudit(unittest.TestCase):
    def setUp(self):
        _, self.seam, self.result = audit.bound_reports()
        self.raw = np.zeros((4,14,54,17))

    def test_complete_then_truncated_or_reordered(self):
        check = audit.check_cases
        check(self.result,self.seam,self.raw)
        rows = self.result["rows"]
        for changed in ([],rows[:-1],rows[::-1],rows[:2]*2):
            with self.assertRaises(AssertionError):
                check(dict(self.result,rows=changed),self.seam,self.raw)
        with self.assertRaises(AssertionError):
            check(self.result,self.seam,self.raw[:3])
        self.raw[-1,-1,-1,-1] = np.nan
        with self.assertRaises(AssertionError):
            check(self.result,self.seam,self.raw)

    def test_stage_reuse(self):
        self.result["stages"][-1]["acquisition_id"] = self.seam["stages"][0]["acquisition_id"]
        with self.assertRaises(AssertionError):
            audit.check_cases(self.result,self.seam,self.raw)

    def test_clock_and_aperture(self):
        t = np.arange(8)/4
        crop = [[0,4],[2,6]]
        audit.check_samples(t,crop,t,crop)
        for times, window in ((t+.01,crop), (t[:-1],crop), (t,crop[::-1])):
            with self.assertRaises(AssertionError):
                audit.check_samples(times,window,t,crop)
        t[3] += .01
        with self.assertRaises(AssertionError):
            audit.check_samples(t,crop,t,crop)
