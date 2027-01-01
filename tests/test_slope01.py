import gzip
from importlib.util import find_spec
import json
import unittest

import numpy as np


@unittest.skipUnless(find_spec("scipy"), "sparse curl and rail controls require SciPy")
class Tangent(unittest.TestCase):
    def test_direct_lattice(self):
        from scripts import ring_slope01 as rail
        for r in (24,28):
            for z in (0.,.5):
                d,l,_ = rail.material(r,.6,z,.5)
                beta = 7.8
                curl,m,_ = rail.operators(r,beta,d,l,True)
                rng = np.random.default_rng(125)
                field = rng.normal(size=d.shape)+1j*rng.normal(size=d.shape)
                def at(i,j,k):
                    return np.roll(field,(i-3*j,-k),axis=(1,2))*np.exp(1j*beta*(3*i+j)/(r*np.hypot(3,1)))
                x,y,z1 = [r*(at(*ijk)-field) for ijk in np.eye(3,dtype=int)]
                expected = np.array([y[2]-z1[1],z1[0]-x[2],x[1]-y[0]])
                np.testing.assert_allclose(curl@field.ravel(),expected.ravel(),atol=1e-11,rtol=0)
                self.assertLess(abs(m-m.getH()).max(),1e-12)

    def test_area_and_moments(self):
        from scripts import review_slope01 as audit
        for r in (24,28):
            self.assertLess(audit.mask(r),1e-10)
        angle = np.arctan2([0,1,1,1],[1,1,2,3])
        for n in range(4):
            self.assertAlmostEqual(audit.weights()@np.cos(n*4*angle),int(n==0),places=12)

    def test_complete_evidence(self):
        from scripts import review_slope01 as audit
        from scripts.ring_slope01 import prediction
        row = json.loads(gzip.decompress((audit.o.EV/"ring-slope01.json.gz").read_bytes()))
        self.assertEqual(row["forecast"],prediction())
        self.assertEqual(row["sha256"],audit.FORECAST)
        self.assertEqual(row["reducer"],audit.o.digest(audit.__file__))
        for r,record in row["meshes"].items():
            self.assertEqual(len(record["inputs"]),9)
            self.assertEqual(len(record["diagnostics"]),8)
            for case in record["diagnostics"]:
                audit.verify(case)
                with self.assertRaises(ValueError):
                    audit.verify(dict(case,margin=-3e-7))
            # Enumerate independently of vectorised predictor axes.
            for tag in ("first","second"):
                residual = []
                for d in record["delta"]:
                    for p in np.reshape(row["forecast"]["predicted"][r][tag],(-1,2)):
                        residual.extend(np.array(d)-p)
                self.assertEqual(audit.metric(residual,.0005),record["forecast"][tag]["index"])
                self.assertEqual(audit.metric(np.outer(residual,record["scale_nm"])),record["forecast"][tag]["motion_nm"])
            self.assertEqual(record["cubic"]["windows"]["total"],288)
            self.assertEqual(record["direct"]["windows"]["total"],72)
