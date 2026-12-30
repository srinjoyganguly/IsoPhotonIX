import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import bend30_distance as d


class Trace(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("meep"),"Requires PyMeep")
    def test_restart_all_patches(self):
        import meep as mp
        mp.verbosity(0)
        def build():
            s = mp.Simulation(cell_size=mp.Vector3(22,2,2),dimensions=3,resolution=8,
                boundary_layers=[mp.PML(.5)],sources=[mp.Source(mp.GaussianSource(.64,fwidth=.16,cutoff=6),
                mp.Ey,mp.Vector3(10,0,0))],Courant=.5)
            s.init_sim()
            monitors = {}
            d.add(d.z.Translation(mp,1),s,0,monitors)
            return s,monitors
        with TemporaryDirectory() as folder:
            a,am = build()
            original = d.c.clock(mp,a,am,Path(folder),"pilot")
            b,bm = build()
            resumed = d.c.clock(mp,b,bm,Path(folder),"pilot")
            self.assertTrue(original["settled"] and resumed["resumes"])
            self.assertEqual(original["history"],resumed["history"])
            ab = d.c.data(a,am)
            restored = d.c.data(b,bm)
            self.assertEqual(len(ab),306)
            self.assertGreater(np.linalg.norm(ab["E52"]),0.)
            for k,v in ab.items():
                np.testing.assert_array_equal(v,restored[k])


class Fit(unittest.TestCase):
    def test_holdout_is_blind(self):
        from scripts.review_bend30_distance import fit, TRAIN, D
        self.assertEqual(TRAIN.sum(),90)
        self.assertFalse(TRAIN[0] or TRAIN[-1])
        wave = np.exp(10.3j*D)[:,None]
        x = wave + .03j*wave.conj()
        fields = [x,1.e-4*np.hstack([1j*x,-x])]
        a = fit(fields,.645)
        self.assertAlmostEqual(a["beta"],10.3,places=10)
        self.assertAlmostEqual(a["recurrence_beta"],10.3,places=10)
        self.assertAlmostEqual(a["reverse"],.03,places=10)
        self.assertLess(a["error"],1.e-10)
        fields[1][40] *= 1j
        b = fit(fields,.645)
        self.assertEqual(b["beta"],a["beta"])
        self.assertGreater(b["error"],.06)
        self.assertEqual(b["worst"],40)
        for bad in [0*x,x[:90]]:
            with self.assertRaises(ValueError):
                fit([bad],.645)
