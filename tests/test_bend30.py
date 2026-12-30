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


class Prediction(unittest.TestCase):
    def test_flux(self):
        from scripts.review_bend30 import signed
        e=np.arange(6)+1j
        h=np.ones(6)-1j
        np.testing.assert_array_equal(signed(e,h),[1,3,5])
        np.testing.assert_array_equal(signed(-e,h),[-1,-3,-5])
        with self.assertRaises(ValueError):
            signed(e,h.real)

    def test_parity(self):
        from scripts.bend30_bands import predict,theta
        from scripts.review_bend30 import compare
        def unit(t):
            return np.exp(1.1j)*np.array([[1j*np.sin(t),np.cos(t)]])
        p,_,u=predict(unit(.45),.01,1.55,.03)
        a,b,d,e=compare(p,unit(.60))
        self.assertEqual((a,d),(2,1))
        self.assertLess(max(b,e),1e-14)
        self.assertEqual(compare(u,unit(.60))[0],0)
        with self.assertRaises(ValueError):
            theta(np.ones((1,2)))

    def test_placement(self):
        from scripts.bend30_placement import contrast
        y,z,yz=np.array([[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
        for base,offset in [(z,True),(y,False),(yz,False),(-z,False)]:
            q=contrast(.04+base*.002,.04-base*.002)
            self.assertEqual(q["dominant"],offset)
            self.assertEqual(q["halved"],not np.array_equal(base,y))
        q=contrast(1+2*y+3*z+4*yz,np.zeros(4))
        np.testing.assert_equal(q["coeff"],[1.,2.,3.,4.])
        q=contrast([0,0,0,0],np.zeros(4))
        self.assertFalse(q["halved"] or q["dominant"])

    def test_anchor(self):
        from scripts.bend30_device import bound
        self.assertGreater(bound(1.,1.,[0,.001,.002]),.002)
        self.assertLess(bound(2.,1.,[.1,.0001,.0002]),.002)
        with self.assertRaises(ValueError):
            bound(3.,1.,[0,1,.001])
