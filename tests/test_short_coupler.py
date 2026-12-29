import gzip
import json
import unittest

import numpy as np

from scripts.measure_short_coupler import native, short
from scripts.predict_short_coupler import estimate
from scripts.project_short_coupler import PREDICTION
from scripts.review_short_coupler import compare, modal, settled, values


class ShortCouplerTests(unittest.TestCase):
    def test_mask_preserves_interface_and_area(self):
        rail=[[-8.25,.062],[-1.,.062],[1.,.062],[8.25,.062],[8.25,.562],[1.,.562],[-1.,.562],[-8.25,.562]]
        mask=dict(polygons=[rail,[[x,-y] for x,y in rail]],straight_extent=8.25,
                  ports=[dict(y=-1.25)],width=.5)
        model=short(mask)
        self.assertEqual((rail[2][0],model["polygons"][0][2][0]),(1.,.25))
        rail[2][1]=.063
        with self.assertRaises(ValueError):
            short(mask)

    def test_propagation_sign_and_parity(self):
        s=np.array([.02j,0,1.,0.])
        y=estimate(s,1.5,2.5,2.625,2.375)
        np.testing.assert_allclose(y,[-.02j,0,2**-.5,-1j*2**-.5],atol=2e-15)
        c=dict(straight=2.5,wavelength_um=1.5,eligible=True,parities=[dict(index=x) for x in (2.625,2.375)])
        self.assertTrue(all(t["status"]=="pass" for t in modal(s,y,c)))
        self.assertTrue(all(t["status"]=="fail" for t in modal(s,y.conjugate(),c)))
        c["eligible"]=False
        self.assertTrue(all(t["status"]=="inconclusive" for t in modal(s,y,c)))

    def test_component_limits_and_settling(self):
        for x,y in ((0,.041),(.9,.88),(.2,.2*np.exp(.121j)),(.9,.9*np.exp(.08j))):
            self.assertEqual(compare(x,y)["status"],"fail")
        self.assertEqual(compare(None,0)["status"],"inconclusive")
        self.assertIsNone(compare(.1,.139)["phase"])
        self.assertEqual(compare(.1,.139)["status"],"pass")
        c=native.C_UM_PER_FS
        d=dict(settled=True,source_end_fs=100/c,elapsed_fs=132/c,history=[[124,1e-4,.002],[132,0,0]])
        self.assertTrue(settled(d))
        d["history"][0][-1]=.00201
        self.assertFalse(settled(d))

    def test_frozen_forecast(self):
        data=json.loads(gzip.decompress(PREDICTION.read_bytes()))
        self.assertEqual(len(data["traces"]),40)
        for mesh in ("16","20"):
            channels=data["models"][mesh]["channels"]
            self.assertTrue(all(c["eligible"] for c in channels))
            self.assertEqual(values([c["predicted"] for c in channels]).shape,(3,4))
