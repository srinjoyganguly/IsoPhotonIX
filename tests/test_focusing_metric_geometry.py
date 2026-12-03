import unittest

import numpy as np

from scripts.metric_focusing_grating import coverage,materials
from scripts.metric_focusing_setup import axes,parameters


class FocusingMetricGeometry(unittest.TestCase):
    def test_etched_groove_and_solid_ridge_are_distinct(self):
        m=parameters("lumerical")
        f=m["fill"];pitch=m["period"]
        x=np.array([.5*(1-f)*pitch,(1-.5*f)*pitch])
        a,b=coverage(m,x-.005,x+.005,np.array([-.003]),np.array([.003]))
        np.testing.assert_allclose(a[:,0],[1.,1.],rtol=0,atol=1e-8)
        np.testing.assert_allclose(b[:,0],[0.,1.],rtol=0,atol=1e-8)

    def test_physical_central_fiber_reference_and_polished_device(self):
        m=parameters("lumerical")
        # Off-chip transverse location lies in the actual core, with physical cladding in the reference below z=.7.
        x=np.array([m["fiber_center_x"]-.01,m["fiber_center_x"],m["fiber_center_x"]+.01])
        y=np.array([-.01,0.,.01]); z=np.array([.35,.38,.81,.84])
        for c in range(3):
            ref=list(materials(m,(x,y,z),c,True))
            dev=list(materials(m,(x,y,z),c,False))
            np.testing.assert_allclose(1/ref[0],m["fiber_core_n"]**2,rtol=3e-6)
            np.testing.assert_allclose(1/dev[0],m["n_oxide"]**2,rtol=3e-6)
            # Ez is on a z cell centre; the Ex/Ey control around the z edge at .81 straddles the oxide polish.
            if c==2:np.testing.assert_allclose(1/dev[-1],m["fiber_core_n"]**2,rtol=3e-6)

    def test_physical_planes_and_domain_are_mesh_independent(self):
        for nm in (40,20):
            (x,y,z),i=axes("lumerical",nm)
            self.assertAlmostEqual((z[i]+z[i+1])/2,.82,places=14)
            self.assertAlmostEqual(np.min(abs(x+25.5)),0.,places=14)
            np.testing.assert_array_equal(y,-y[::-1])
