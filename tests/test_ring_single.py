import unittest

import numpy as np

from scripts import measure_ring_single as run
from scripts import review_ring_single as review


class SingleBus(unittest.TestCase):
    def test_remove_only_upper_strip(self):
        g = dict(shape=[2,262,16],resolution=24,vertical_center_shift_cells=.5,
                 pml=16,width_um=.4,height_um=.18,bus_y_um=3.6)
        inv = np.ones((9,*g["shape"]),np.float32)
        inv[0,:,213:223,6:12] = .25
        inv[4,:,212:223,6:12] = .25
        inv[8,:,213:223,6:11] = .25
        old = np.ones_like(inv)
        inv[8,:,40,7] = old[8,:,40,7] = .125
        links = np.zeros((4,*g["shape"]),np.float32)
        links[2,0,211,6] = .1  # Ey at 210, outside upper strip
        self.assertEqual(run.remove_bus(inv.copy(),links,g),[120,132,100])
        for edge,j in ((0,212),(2,223)):
            bad = links.copy()
            bad[edge,0,j,6] = .1  # Ex outside but Ey inside
            with self.assertRaisesRegex(ValueError,"endpoint"):
                run.remove_bus(inv.copy(),bad,g)
        run.remove_bus(inv,links,g)
        np.testing.assert_array_equal(inv,old)
        with self.assertRaisesRegex(ValueError,"footprint"):
            run.remove_bus(inv,links,g)

    def test_single_stage_and_frozen_box(self):
        env = run.bind(run.arm.campaign).__globals__
        self.assertEqual(env["ROLES"],("lower-only",))
        self.assertIs(env["install"],run.install)
        self.assertEqual(set(run.SINGLE),{24,28})
        for m,(digest,counts) in run.SINGLE.items():
            self.assertEqual(len(digest),64)
            self.assertTrue(all(n>0 for n in counts))
        with self.assertRaises(ValueError):
            run.receivers({}, "loaded")

    def test_negative_share_and_signed_flux_closure(self):
        # L=1, O=0.5, S=1.5 times the same negative-power wave, plus common R.
        wave = np.array([1.,0.,0.,-1.])[None,:,None,None].repeat(2,axis=0)
        raw = [v*wave for v in (.25,.75,1.75,1.25)]
        real = review.aperture(raw,1,np.array([[.5,.5]]))
        phasor = review.aperture([v*(1+1j) for v in raw],1,None)
        expected = [-1,.5,1,.5,1.25,-2,-.25,-2.25,-1,-.25,-1,-.25,1,-1,
                    -.5625,-3.0625,-1.5625,.5,1,.5,.5,1,.5]
        np.testing.assert_allclose(real[0],expected)
        np.testing.assert_allclose(phasor,[expected,expected])
        # A common background cannot change B,C,D. Raw flux does change.
        altered = review.aperture([v+wave for v in raw],1,np.array([[.5,.5]]))
        np.testing.assert_allclose(altered[:,:14],real[:,:14])
        with self.assertRaisesRegex(ValueError,"Degenerate"):
            review.aperture([raw[0],raw[-1],raw[2],raw[-1]],1,None)

    def test_no_dominance_without_coverage(self):
        effects = np.zeros((54,2,6))
        effects[:,:,0] = .7
        effects[1,:,0] = .1
        row = dict(mesh=24,status=("F"+"-"*17)*2,single=[dict(isolated=False)]*18,
                   faces=[None]*54,apertures=effects)
        summary = review.summarize(row)
        self.assertEqual(review.decision([summary],"primary"),"upper loading")
        self.assertEqual(review.decision([summary],"with_single"),"insufficient coverage")
        effects[36,1,0] = .5
        self.assertEqual(review.decision([review.summarize(row)],"primary"),"mixed")
        effects[:,:,0] = .4
        self.assertEqual(review.decision([review.summarize(row)],"primary"),"continuation")
