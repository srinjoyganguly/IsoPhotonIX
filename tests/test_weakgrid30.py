from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import solve_weakgrid30 as s


@unittest.skipUnless(find_spec("scipy"),"Requires SciPy")
class Conforming(unittest.TestCase):
    def test_basis_direction(self):
        from scripts.review_weakgrid30 import convert
        g=np.exp(1j*np.array([.4,-1.7]))
        S=np.array([[.1j,.9],[.91,-.03j]])
        fields=np.array([[.8,.6j],[.6j,.8]])
        for incident in np.eye(2):
            u=np.linalg.solve(fields,incident)
            v=np.linalg.solve(fields*g,incident)
            np.testing.assert_allclose((fields*g)@convert(S,g)@v,fields@S@u,atol=1e-14,rtol=0)

    def test_aligned(self):
        for n in (48,72):
            y,z=s.axes(n)
            self.assertTrue(.23 in y and .25 in y and .11 in z)
            for u in (y,z):
                self.assertEqual(u[-1],8.)
                self.assertTrue((np.diff(u)>0).all())
            for w in s.g.WIDTH:
                self.assertAlmostEqual(s.g.material(y,z,w)[-1],w*.22)

    def test_curl_and_dual(self):
        y=np.array([0,.1,.23,.25,.3,4,6,7,8])
        z=np.array([0,.08,.11,.18,1,4,6,7,8])
        for w in s.g.WIDTH:
            (a,b,c),_,v,*_=s.blocks(y,z,w)
            np.testing.assert_allclose((a@b).toarray(),c.toarray(),atol=2e-11,rtol=1e-13)
            for f in (a,b):
                q=v[:,None]*f.toarray()
                np.testing.assert_allclose(q,q.T,atol=1e-12,rtol=0)
        self.assertTrue(np.all(np.array(s.controls())<=[1e-9,1e-7,1e-7]))

    def test_checkpoint(self):
        from scipy.sparse import diags
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            root,_=s.advance(p,"test")
            b=np.array([.3,3,14j,2000j])
            def run():
                return root(1,diags(b*b).tocsc(),np.eye(4),96)
            x=run()
            np.testing.assert_allclose(x,np.diag(1/b),rtol=1e-7,atol=0)
            np.testing.assert_array_equal(x,run())
            (p/"partial-1.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"Broken partial"):
                run()
