import unittest

import numpy as np

from scripts import measure_ring_single as run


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
