from importlib.util import find_spec
import unittest


class Refine(unittest.TestCase):
    @unittest.skipUnless(find_spec("meep"),"Requires native Meep")
    def test_source_clock(self):
        import meep as mp
        # Small periodic cell at the registered time step, no device fields.
        pulse=mp.GaussianSource(1/1.55,fwidth=.22,cutoff=3.5)
        sim=mp.Simulation(cell_size=mp.Vector3(2,2,2),resolution=8,Courant=8/96,
            sources=[mp.Source(pulse,mp.Ey,center=mp.Vector3())])
        self.addCleanup(sim.reset_meep)
        sim.run(until_after_sources=35)
        self.assertEqual(sim.timestep(),6415)
        sim.run(until=30)
        self.assertEqual(sim.timestep(),9295)
