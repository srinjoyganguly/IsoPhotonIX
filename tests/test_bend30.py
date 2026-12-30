import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import bend30_clock as c


class Clocks(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("meep"),"Requires PyMeep")
    def test_restart_with_dft(self):
        import meep as mp
        mp.verbosity(0)
        cell=[4,2,2]
        def setup():
            s=mp.Simulation(cell_size=mp.Vector3(*cell),dimensions=3,resolution=8,
                boundary_layers=[mp.PML(.5)],sources=[mp.Source(mp.GaussianSource(.6,fwidth=.16,cutoff=6),
                mp.Ey,mp.Vector3(-1,0,0))],symmetries=[mp.Mirror(mp.Z)],Courant=.5)
            s.init_sim()
            mon={i:s.add_flux(.6,.08,3,mp.FluxRegion(center=mp.Vector3(i-.5),
                 size=mp.Vector3(0,1,1),direction=mp.X),decimation_factor=1) for i in (0,1)}
            return s,mon
        a,am=setup()
        baseline=c.native.run_until_settled(mp,a,am,dict(cell=cell),300,32)
        with TemporaryDirectory() as tmp:
            b,bm=setup()
            c.clock(mp,b,bm,Path(tmp),"same")
            s,mon=setup()
            with self.assertRaisesRegex(ValueError,"Changed simulation"):
                c.clock(mp,s,mon,Path(tmp),"different")
            info=c.clock(mp,s,mon,Path(tmp),"same")
            self.assertTrue(baseline["settled"] and info["resumes"])
            self.assertEqual(baseline,{k:info[k] for k in baseline})
            for k,v in c.data(a,am).items():
                np.testing.assert_array_equal(v,c.data(s,mon)[k])
