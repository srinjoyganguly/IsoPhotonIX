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
