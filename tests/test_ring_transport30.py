import unittest

import numpy as np

from scripts import ring_transport30 as t


class Transport(unittest.TestCase):
    def test_reciprocal_orders_and_known_displacement(self):
        w = t.z.WAVES
        anchors = np.array([1.52,1.55,1.58])
        order = t.orders(w,anchors)
        np.testing.assert_allclose(t.orders(anchors,anchors),[1,0,-1],atol=1e-14)
        def data(values):
            return dict(valid=np.ones(len(w),bool),beta=np.tile(values,(3,1)))
        a = data(7+order/t.R)
        b = data(7+(order-t.orders(1.555,anchors))/t.R)
        out = t.predict(anchors,a,b,[0.]*4)
        for v in out["shifts_nm"].values():
            np.testing.assert_allclose(v,5.,atol=1e-10)
        b["valid"][np.where(w==1.55)[0]]=False
        blocked=t.predict(anchors,a,b,[0.]*4)
        self.assertTrue(all(x is None for row in blocked["shifts_nm"].values() for x in row))

    def test_no_extrapolation_or_branch_selection(self):
        w=np.arange(4.)
        for curve in ([1.,.1,.2,-1.], [1.,0.,0.,-1.], [5.,4.,2.,1.], [2.,1.,.5,0.], [2.,1.,np.nan,-1.]):
            self.assertIsNone(t.crossing(w,np.array(curve)))
