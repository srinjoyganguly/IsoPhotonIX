import unittest

import numpy as np

from scripts import review_ring_slots as slots


class SlotPredictionTests(unittest.TestCase):
    def test_resolved_west_east_and_nonadditive(self):
        s=np.ones((54,4,1,1))
        s[:,1:3]=0
        mask=np.ones(54,bool)
        for a,b,pos in ((1.2,1.04,8),(1.04,1.2,9)):
            expected=slots.scores(s,a*s,b*s,1.24*s,2)
            for values in (expected,slots.scores(s*1j,a*s*1j,b*s*1j,1.24*s*1j,2),
                           slots.scores(s,a*s,b*s,1.24*s,2,np.eye(54)/2)):
                np.testing.assert_allclose(values,expected,atol=1e-12)
                counts=slots.summary(values,mask)
                self.assertEqual(counts[pos],54)
                self.assertEqual(counts[17-pos],0)
                self.assertEqual(counts[6:8],[54,54])
            bad=slots.scores(s,a*s,b*s,1.5*s,2)
            np.testing.assert_allclose(bad[:,16],.26/.5)
            self.assertEqual(slots.summary(bad,mask)[pos],0)

    def test_cancellation_and_ineligible(self):
        s=np.zeros((54,4,2,1))
        s[:,0]=1
        s[:,3]=-1
        a=slots.scores(s,.9*s,1.1*s,s,2)
        keep=np.arange(54)<12
        self.assertEqual(slots.summary(a,keep)[:10],[12,12]+[0]*8)
        self.assertTrue((a[:,3]<0).all())
        # A small perturbation can have an unambiguous ratio without
        # constituting a resolved disagreement.
        a=slots.scores(s,s,1.01*s,1.01*s,2)
        self.assertEqual(slots.summary(a,keep)[:10],[12,0]+[12]*5+[0]*3)
