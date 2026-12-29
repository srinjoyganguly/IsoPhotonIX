import json
import unittest
from pathlib import Path

import numpy as np

from scripts import review_bend_opposite as r


class OppositeTests(unittest.TestCase):
    def test_weak_eligibility_and_wrong_sign(self):
        a=np.array([0.,.3,.8])
        b=np.array([.041,.3*np.exp(.13j),.8*np.exp(.08j)])
        self.assertEqual(r.gates(a,b,True),"fff")
        self.assertEqual(r.gates(a,b,False),"iii")
        with self.assertRaises(ValueError):
            r.column(np.zeros((2,4,2)))
        ref=dict(reference_pass=True,planes_um=[9.5,-9.5],meep_H=[1,0],fdtdx_H=[1,0])
        c=dict(eligible=True,straight=2,wavelength_um=1)
        b=dict(modes=[dict(ok=True,index=2.001)],wavelength_um=1)
        self.assertAlmostEqual(r.straight(1,ref,c,b)[0],.038*np.pi)
        b["modes"][0]["index"]=1.998
        with self.assertRaises(ValueError):
            r.straight(1,ref,c,b)

    def test_independent_relative_phases(self):
        result=r.packet("circuit-bend-opposite")
        self.assertEqual(result["plan"],r.digest(r.w.PLAN))
        self.assertEqual(result["review"],r.digest(Path(r.__file__)))
        self.assertEqual(result["worker"],r.digest(Path(r.w.__file__)))
        old=json.loads((r.DOC/"hierarchy-straight-referenced.json").read_bytes())
        def modes(x):
            a,b=x.T
            return np.column_stack((a,b,a+b,b-a))

        for m in (16,20):
            t=result[str(m)]
            self.assertTrue(t["settled"])
            self.assertLessEqual(t["incident_error"],1e-8)
            self.assertEqual(t["mirror"],"p"*12)
            x=r.column(t["s"])[:,:2]
            ports=[v["amplitudes"] for v in old["ports"] if v["incoming"]=="right_upper"]
            y,z=[np.array([complex(*p[k+str(m)]["signed_device"]) for p in ports]).reshape(3,2)
                 for k in ("meep","fdtdx")]
            refs=[h for h in old["straight_references"] if h["mesh"]==m and h["launch"]=="right_upper"]
            a,b=[np.array([complex(*h[k+"_H"]) for h in refs])[:,None] for k in ("meep","fdtdx")]
            self.assertGreater(min(abs(modes(u)).min()**2 for u in (x,y,z)),.02)
            shift=np.angle(modes(x)*modes(y).conj())
            error=np.angle(modes(x/a)*modes(z/b).conj())
            np.testing.assert_allclose(t["shift_error"],np.stack((shift,error),axis=2).reshape(-1,2),atol=2e-14,rtol=0)
            self.assertEqual(t["phase"],"p"*12)
            self.assertLess(shift.max(),0)
            self.assertLessEqual(abs(error).max(),.12)
            pred,actual,err=np.array(t["straight"]).T
            np.testing.assert_allclose(actual,np.angle(b/a).ravel(),atol=1e-14)
            self.assertLessEqual(abs(err).max(),.12)
            gap=r.packet("circuit-gap-phase")["runs"][str(m)]["bands"]
            rows=[v for g in gap for v in g["rows"] if v["launch"]=="right_upper" and v["parity"]==1]
            np.testing.assert_allclose(err,[v["fdtdx_straight"]-v["meep_straight"] for v in rows],
                                       atol=1e-12,rtol=0)
            for key,q in (("raw",x),("excess",x*np.exp(1j*actual[:,None])),
                          ("predicted",x*np.exp(1j*pred[:,None]))):
                good=(abs(q-z)<=.06)&(abs(np.angle(q/z))<=.12)&(abs(abs(q)**2-abs(z)**2)<=.035)
                self.assertEqual(t[key],"".join(np.where(good,"p","f").ravel()))

    def test_phase_only_cannot_fix_mesh_power(self):
        d=r.packet("circuit-bend-opposite")
        a,b=[r.column(d[k]["s"])[:,:2] for k in ("16","20")]
        power=abs(a)**2-abs(b)**2
        np.testing.assert_allclose(power,d["mesh_power"],atol=2e-15)
        self.assertTrue(np.all(abs(power)>.035))
        self.assertEqual(d["mesh"],"ffpp"*3)
        for k in ("16","20"):
            self.assertEqual(d[k]["null_straight"],"f"*6)
            self.assertEqual(d[k]["cut_straight"],("p" if k=="16" else "f")*6)
