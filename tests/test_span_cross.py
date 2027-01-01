"""Analytic plane waves with exactly known incident Gram and return matrix."""
import unittest

import numpy as np

from scripts.span_cross import assess, matrices


class CrossBeam(unittest.TestCase):
    def beams(self,r):
        incident=np.zeros((2,6,2,1),complex)
        incident[:,0,:,0]=np.sqrt(2)*np.eye(2)
        incident[:,4]=-incident[:,0]
        scattered=np.tensordot(r.T,incident,axes=1)
        scattered[:,4]*=-1
        m=np.array([[1,.99j],[0,np.sqrt(1-.99**2)]])
        a,b=[np.tensordot(m.T,z,axes=1) for z in (incident,scattered)]
        return a,b,np.ones((2,1)),np.zeros(2),np.diag(m.T@r@m)

    def test_reciprocal(self):
        r=np.diag([.3j,.5])
        beams=self.beams(r)
        g,reflection,h=matrices(*beams[:3])
        self.assertAlmostEqual(g[0,1],.99j)
        self.assertAlmostEqual(reflection[0,1],-.297)
        row=assess(*beams)
        self.assertEqual(row["passed"],[True]*3)
        np.testing.assert_allclose(row["collected"],[.25,.09])
        np.testing.assert_allclose(row["signed"],[.09,.25])

    def test_hidden_asymmetry_and_gain(self):
        row=assess(*self.beams(np.array([[0,.01],[0,1.01]])))
        self.assertEqual(row["passed"],[True,False,False])
        self.assertAlmostEqual(row["orthogonal"],.01)

    def test_dependent(self):
        x,y,area,b,d=self.beams(np.eye(2))
        x[1]=x[0]
        y[1]=y[0]
        with self.assertRaisesRegex(ValueError,"dependent"):
            assess(x,y,area,b,np.ones(2))

    def test_saved_matrices_via_generalised_power(self):
        from scripts.span_cross import PLAN, v
        doc=v.read(PLAN.with_suffix(".json.gz"))
        self.assertEqual(len(doc["cases"]),5)
        for row in doc["cases"]:
            def unpack(k):
                z=np.array(row[k])
                return z[...,0]+1j*z[...,1]
            g,r,h,b=map(unpack,("G","R","H","guide"))
            guide=np.outer(b.conj(),b)
            raw=abs(r[0,1]-r[1,0])
            self.assertAlmostEqual(row["raw"],raw)
            self.assertAlmostEqual(row["orthogonal"],raw/np.sqrt(np.linalg.det(g).real))
            for name,y in (("signed",h),("collected",r.conj().T@np.linalg.solve(g.T,r))):
                poles=np.linalg.eigvals(np.linalg.solve(g,y+guide))
                np.testing.assert_allclose(sorted(row[name]),np.sort(poles),atol=1e-8,rtol=0)
            self.assertEqual(row["passed"],[row["raw"]<=.005,row["orthogonal"]<=.005,max(row["collected"])<=1.000001])
