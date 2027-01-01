import unittest

import numpy as np

from scripts import half_circuit01 as h


class PlaneIsolation(unittest.TestCase):
    def test_planes(self):
        x = np.array([-10.,-9.5,-8.,-.02,.02,8.,9.5,10.])
        y,z = np.arange(-2,2.25,.25),np.array([0,.25])
        v = np.zeros((len(x),len(y),len(z)))
        v[4] = 1/1.45**2
        v[4,abs(y)==1.25,0] = 1/3.48**2
        for control in (True,False):
            u = h.straight(v,x,y,z,control)
            flag = (abs(x)<9.5)&((x<0)|control)
            for i in range(len(x)):
                np.testing.assert_array_equal(u[i],v[4 if flag[i] else i])
        with self.assertRaises(ValueError):
            h.straight(v,x+.1,y,z,False)
        with self.assertRaises(AssertionError):
            h.straight(v,x,y+1,z,True)


class TwoSections(unittest.TestCase):
    def test_reduction_and_mismatch(self):
        from scripts import review_half_circuit01 as d
        wave = np.array([1.60,1.55,1.50])
        phases = np.exp(1j*wave)
        t = phases[:,None]*np.array([.3j,.8])
        u = phases[:,None]*np.array([.02+.01j,-.03j])
        first = d.complete(t,u)
        block = d.model(16,"1",wave,2*np.pi*2.5/wave,first,"0"*64)
        d.reject(block)
        expected = d.cascade(t,u)
        np.testing.assert_allclose(d.readout(d.network(block)),expected,atol=1e-14,rtol=0)
        swapped = d.readout(d.network(block,cross=True))
        np.testing.assert_allclose(swapped[:,:2,3],expected[:,1::-1,3],atol=1e-14,rtol=0)
        self.assertGreater(abs(d.readout(d.network(block,length=.25))-expected).max(),.1)
        np.testing.assert_allclose(d.cascade(t*phases[:,None],u,phases[:,None]**2),
                                   expected,atol=1e-14,rtol=0)
        with self.assertRaisesRegex(ValueError,"Singular"):
            d.cascade(t,np.tile([0.,1.],(3,1)))

    def test_unequal_order(self):
        from scripts import mix_circuit01 as d
        m = np.array([[.2j,.83]])
        n = np.array([[-.16j,.7]])
        a,b = (m,m*.09),(n,n*.05)
        s = d.asymmetric(a,b)
        np.testing.assert_allclose(s,s.transpose(0,2,1),atol=1e-14)
        np.testing.assert_allclose(s,d.asymmetric(b,a)[:,::-1,::-1],atol=1e-14)
        self.assertGreater(abs(s[0,0,0]-s[0,3,3]),.01)
        np.testing.assert_allclose(d.asymmetric(a,a),d.d.cascade(*a),atol=1e-14)
