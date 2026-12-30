from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import measure_weak30 as m
from scripts import solve_weak30 as k
from scripts.review_weak30 import reaction,translate


class WeakStep(unittest.TestCase):
    def test_local_reaction(self):
        v=np.array([[1.,.2],[.3,.7],[-.6,-1.4],[2.,.4]])*np.exp(.9j)
        r=.03-.02j
        u=v.copy()
        u[:2]*=1+r
        u[2:]*=1-r
        self.assertAlmostEqual(reaction(u,v,np.array([.25,.75])),r)

    def test_translation(self):
        # Compute path sums in extended precision before comparing unit phasors.
        n=np.array([6.13,5.96],dtype=np.longdouble)
        for i,w in enumerate((500,460)):
            a,b=n[::1-2*i]
            for d in (0,m.shift(w)):
                phase=lambda x:np.exp(1j*x)
                r=(a-b)/(a+b)
                t=np.sqrt(1-r*r)
                fields=[r*phase(2*a*(1.25+d)),t*phase(a*(1.25+d)+b*(1.25-d))]
                np.testing.assert_allclose(translate(*fields,[a,b],d),
                                           [r*phase(2.5*a),t*phase(1.25*(a+b))],atol=1e-15,rtol=0)

    @unittest.skipUnless(find_spec("scipy"),"Requires SciPy")
    def test_branches_and_fresnel(self):
        from scipy.sparse import eye,diags
        beta=np.array([2,5,2j,13j])
        q=k.root(diags(beta**2).tocsc(),np.eye(4),48)
        np.testing.assert_allclose(q,np.diag(1/beta),atol=1e-10,rtol=0)
        for a,b in [(2.,5.),(5.,2.),(2.,2.)]:
            pair=[(eye(3),eye(3)*v*v) for v in (a,b)]
            e=np.eye(3)[:,:1]/np.sqrt([a,b])
            d=np.vstack([e*[-1,1],-e*[a,b]])
            l,r,h,err,test=k.solve(d,k.projecting(pair,1))
            self.assertLess(max(err,test),1e-11)
            refl=(a-b)/(a+b)
            trans=2*np.sqrt(a*b)/(a+b)
            np.testing.assert_allclose([l[0]*np.sqrt(a),r[0]*np.sqrt(b)],[[refl,trans],[trans,-refl]],atol=1e-11)

    @unittest.skipUnless(find_spec("meep"),"Requires CPU Meep")
    def test_monitor_restart(self):
        import meep as mp
        def setup():
            s=mp.Simulation(cell_size=mp.Vector3(2,2,2),resolution=8,default_material=mp.Medium(epsilon=2.125),
                boundary_layers=[mp.PML(.5)],symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],
                sources=[mp.Source(mp.GaussianSource(.646,fwidth=.22,cutoff=3.5),mp.Ey,
                                   center=mp.Vector3(-.125,.2,0))])
            pos=mp.Vector3(.125)
            size=mp.Vector3(0,1,1)
            field=s.add_dft_fields([mp.Ey],[.646],center=pos,size=size)
            flux=s.add_flux(.646,0,1,mp.FluxRegion(center=pos,size=size))
            s.init_sim()
            return s,field,flux
        def finish(s,field,flux):
            s.run(until_after_sources=2)
            data=s.get_flux_data(flux)
            result=np.r_[s.get_array(component=mp.Ey).ravel(),s.get_dft_array(field,mp.Ey,0).ravel(),data.E,data.H]
            s.reset_meep()
            return result
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            sim=setup()
            sim[0].run(until=16)
            m.checkpoint(sim[0],folder,"trial")
            exact=finish(*sim)
            other=setup()
            m.restore(mp,other[0],folder,"trial")
            np.testing.assert_array_equal(finish(*other),exact)
