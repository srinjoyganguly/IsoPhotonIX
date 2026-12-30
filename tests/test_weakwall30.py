from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("meep"),"Requires native Meep")
class Directions(unittest.TestCase):
    def test_outgoing(self):
        import meep as mp
        from scripts.balance_weak30 import faces
        src=mp.Source(mp.GaussianSource(1/1.55,fwidth=.22),mp.Ex,center=mp.Vector3())
        s=mp.Simulation(cell_size=mp.Vector3(6,6,6),resolution=6,
                        boundary_layers=[mp.PML(.5)],sources=[src],
                        symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)])
        walls=list(faces(s))
        s.run(until_after_sources=15)
        v=[mp.get_fluxes(w)[0] for w in walls]
        s.reset_meep()
        self.assertGreater(min(v),0)
        self.assertAlmostEqual(v[0],v[1])
        self.assertAlmostEqual(v[2],v[3])
