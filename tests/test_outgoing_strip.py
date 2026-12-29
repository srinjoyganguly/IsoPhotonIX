import gzip
import json
from pathlib import Path
import unittest

import numpy as np

from scripts.outgoing_strip import B, K, decay, green, mode
from scripts.check_outgoing_strip import REPORT, score
from scripts.reduce_outgoing_strip import bracket, contour, digest, EXTRA, run


class Outgoing(unittest.TestCase):
    def test_impulse_and_outward_branch(self):
        r=10
        b=1.8*K
        g=green(b,r,100,6)
        lhs=(b*b-B*K*K+4*r*r)*g
        for i in (0,1):
            lhs-=r*r*(np.roll(g,1,i)+np.roll(g,-1,i))
        lhs[6,6]-=1
        self.assertLess(abs(lhs[1:-1,1:-1]).max(),1e-13)
        q=decay(-.25,r)
        self.assertAlmostEqual(np.exp(-q).imag*r,.5*np.sqrt(1-(.25/r)**2))

    def test_real_root_and_perturbation(self):
        r=16
        for k in (0.,.001):
            row,f=mode(480,r,k)
            beta=f["beta"]
            self.assertLess(max(row["curls"]),1e-10)
            self.assertLess(abs(contour(f["E"],f["H"],f["eps"],r,.75,2*beta.imag)[2]),1e-10)
            if k:
                self.assertGreater(beta.imag,0.)
            else:
                ends=row["endpoints"]
                n=complex(*row["index"])
                self.assertTrue(bracket(n,r,ends)["passed"])
                ends[1]["negative"]=ends[0]["negative"]
                self.assertFalse(bracket(n,r,ends)["passed"])

    def test_power_sign_and_reversed_field(self):
        r=8
        x=np.arange(3*r)
        e,h=np.zeros((2,3,len(x),len(x)),complex)
        e[1]=h[2]=1
        e[2]=(x[:,None]-1.5*r)/r
        h[0]=1
        np.testing.assert_allclose(contour(e,h,e.real,r,.75,1.),[1.,0.,0.])
        pair=np.stack((e[1],e[2],h[1],h[2]))
        self.assertAlmostEqual(score(pair,pair),1.)
        pair[2:]*=-1
        self.assertAlmostEqual(score(np.stack((e[1],e[2],h[1],h[2])),pair),0.)

    def test_recorded_sources_and_checks(self):
        run.check()
        study=json.loads(gzip.decompress(REPORT.read_bytes()))
        for key,name in (("solver","outgoing_strip"),("worker","measure_outgoing_strip"),
                         ("review","reduce_outgoing_strip")):
            self.assertEqual(study[key],digest(Path("scripts",name+".py")))
        self.assertEqual(study["protocol"],digest(run.RULE))
        self.assertEqual(study["contour"],digest(EXTRA))
        self.assertEqual(len(study["cases"]),8)
        self.assertEqual(len(study["tests"]),8)
        for key,c in study["cases"].items():
            self.assertTrue(c["identity"])
            base,lossy=c["stages"]
            self.assertTrue(base["passed"] and lossy["passed"])
            if key.endswith("open"):
                self.assertEqual(base["bracket"]["channels"],0)
                self.assertTrue(base["bracket"]["passed"])
        for check in study["tests"].values():
            self.assertTrue(check["identity"])
            self.assertTrue(all(x["passed"] for x in [*check["index"],check["loss"]]))
