import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import bend30_shift as z, review_bend30_z as r


class Translation(unittest.TestCase):
    def test_margins(self):
        with self.assertRaises(ValueError):
            z.offset(2)
        for q in (0,1):
            centre=z.offset(q)
            inside=(4+2/z.M)/2-.75
            gap=inside-np.array([centre,-centre])
            np.testing.assert_allclose((gap-1.25)*48,[2-q,2+q])
            np.testing.assert_allclose((gap-.125)*48,[56-q,56+q])

    def test_prediction_change(self):
        def pair(a):
            return np.stack([1j*np.sin(a),np.cos(a)],axis=-1)
        a=np.array([.3,.4,.5])
        x,y=pair(a),pair(a+.1)
        models=[dict(theta=t,power=abs(v)**2) for v,t in ((x,a),(y,a+.1+np.pi))]
        score=r.paired(models,x,y)
        self.assertEqual((score["count"],score["phase_count"]),(6,3))
        np.testing.assert_allclose(score["angle"],0,atol=2e-15)
        self.assertEqual(r.paired(models,y,x)["count"],0)

    def test_anchor_translation(self):
        class Point:
            def __init__(self,x,y,h=0):
                self.xyz=np.array([x,y,h])
            def __add__(self,b):
                return Point(*(self.xyz+b.xyz))

        api=SimpleNamespace(Vector3=Point)
        class Simulation:
            def get_eigenmode(self):
                return SimpleNamespace(amplitude=lambda p,k:p.xyz)
            def get_eigenmode_coefficients(self):
                return True
        detector=Simulation()
        def inspect(api,s,m,port,cfg,sign,res):
            self.assertTrue(s.get_eigenmode_coefficients())
            return [s.get_eigenmode().amplitude(api.Vector3(1,2),0)]
        with patch.object(z,"model",return_value={"ports":[None]}),patch.object(z.c.native,"project",inspect):
            np.testing.assert_allclose(z.project(api,detector,None,0,1,-1),[1,2,1/48])

    @unittest.skipUnless(importlib.util.find_spec("meep"),"Requires PyMeep")
    def test_face_sampling(self):
        import meep as mp
        mp.verbosity(0)
        def profile(n,origin,q):
            api=z.Translation(mp,q)
            vertices=[mp.Vector3(x,y,-.125) for x,y in ((-2,-.25),(2,-.25),(2,.25),(-2,.25))]
            core=api.Prism(vertices=vertices,height=.25,material=mp.Medium(index=3.48))
            s=api.Simulation(cell_size=mp.Vector3(.125,2,n/24),dimensions=3,resolution=24,geometry=[core],
                geometry_center=mp.Vector3(0,0,origin/24),ensure_periodicity=False,
                boundary_layers=[mp.PML(.25,direction=a) for a in (mp.Y,mp.Z)],
                default_material=mp.Medium(index=1.45))
            s.init_sim()
            low=s.fields.gv.iloc(1,0).in_direction(2)
            u=np.arange(-10+low%2,11,2)
            values=np.array([s.fields.get_chi1inv(1,1,mp.vec(0,0,v/48)) for v in u])
            s.reset_meep()
            return low,u,values
        self.assertEqual(profile(97,0,0)[0],-96)
        low,_,values=profile(97,-.5,0)
        self.assertEqual(low,-97)
        # Diagnostic specific to the pinned PyMeep 1.35 geometry_center trial.
        if mp.__version__=="1.35.0":
            self.assertGreater(max(abs(values-values[::-1])),.1)
        for q in (0,1):
            low,u,v=profile(98,0,q)
            self.assertEqual(low,-98)
            f=np.clip(3.5-abs(u-q)/2,0.,1.)
            np.testing.assert_allclose(v,1/((1-f)*1.45**2+f*3.48**2),rtol=0,atol=1e-12)
