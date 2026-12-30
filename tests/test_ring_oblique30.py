import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("scipy"),"SciPy sparse control")
class Diagonal(unittest.TestCase):
    def test_tangent(self):
        from scripts import ring_oblique30 as o
        for kind in o.BANDS:
            for r in (24,28):
                for z in (0,.5):
                    with self.subTest(case=(r,z,kind)):
                        self.control(o,kind,r,z)

    def control(self,o,kind,r,z):
        diag=int(kind!="bus")
        beta=7.9
        D,L,_=o.material(r,.5,z,kind)
        C,M=o.operators(beta,r,D,L,diag)
        n,m=D.shape[1:]
        scale=np.sqrt(1+diag)
        a=beta/(scale*r)
        b=2*np.pi/n
        c=4*np.pi/m
        p=np.arange(n)[:,None]
        s=np.arange(m)
        d=r*(np.exp(1j*np.array([a-diag*b,a*diag+b,c]))-1)
        h=(np.array([d[1],-d[0],0])[:,None,None]*np.exp(1j*(b*p+c*s))).ravel()
        expected=h*np.vdot(d,d)
        self.assertLess(np.linalg.norm(C@(C.getH()@h)-expected)/np.linalg.norm(expected),1e-10)
        rng=np.random.default_rng(7)
        src=rng.normal(size=D.shape)+1j*rng.normal(size=D.shape)
        def at(i,j,k=0):
            return src[:,(p+j-diag*i)%n,(s+k)%m]*np.exp(1j*a*(i+diag*j))
        x,y,t=[r*(at(*offset)-src) for offset in np.eye(3,dtype=int)]
        curl=np.array([y[2]-t[1],t[0]-x[2],x[1]-y[0]])
        ans=D*src
        for link,(i,j) in zip(L,o.OFFSETS):
            ans[0]+=link*at(i,j)[1]
            ans[1]+=link[(p-j+diag*i)%n,s]*at(-i,-j)[0]
        for op,v in ((C,curl),(M,ans)):
            self.assertLess(np.linalg.norm(op@src.ravel()-v.ravel())/np.linalg.norm(v),1e-10)
        self.assertLess(abs(M-M.getH()).max(),1e-10)
