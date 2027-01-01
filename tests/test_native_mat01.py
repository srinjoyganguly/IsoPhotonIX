import unittest

import numpy as np

from scripts import review_native_mat01 as m


class Native(unittest.TestCase):
    def test_linear_and_signed_quadratic_reconstruction(self):
        modes = np.array([[.642,.002],[.672,.0018]])
        t = np.arange(1283)/8
        x = np.c_[m.q.o.p.basis(t,modes),np.ones(len(t))]
        def measure(v):
            # Pure lower-line storage. All six surfaces have equal power.
            u = np.sum(v[:,:2]**2,axis=1)
            flux = .002*u/6
            values = np.tile(flux[:,None],(1,42))
            values[:,0] = values[:,9] = u
            for j in range(4):
                values[:,19+6*j] *= 5
            values[:,16:18] *= 5
            return np.c_[np.zeros(len(v)),v[:,:3],values]
        y = measure(x)
        y[:,0] = t
        ids = (8*m.n.T).astype(int)
        a = x[ids]
        i,j = np.triu_indices(len(a),1)
        held = measure(m.n.W[None,:]@a)[0]
        sums = measure(a[i]+a[j])
        g,_ = m.n.matrix(y[ids],sums,held)
        for start in (20,40,60):
            result,check = m.trial((y,g),start,modes)
            self.assertTrue(check["ok"])
            np.testing.assert_allclose(result[:,0],.002,rtol=1e-10)
            np.testing.assert_allclose(result[0],result[1],rtol=1e-10)
            self.assertLess(max(check["held"]),1e-10)
        held[4] *= .99
        with self.assertRaises(ArithmeticError):
            m.n.matrix(y[ids],sums,held)
