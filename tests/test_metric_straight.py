import unittest
import numpy as np
from scripts.measure_metric_straight import transfer, mode
from scripts.review_metric_straight import waves


class Straight(unittest.TestCase):
    def test_uniform(self):
        z=np.arange(-1.,1.1,.02)
        inv=np.full((3,len(z)-1),.25)
        w,k,f=mode(z,inv,1550)
        q=2*np.sin(.5*w)/(.299792458*.036)
        n=len(z)-2
        np.testing.assert_allclose(k*k,4*q*q-(100*np.sin(np.pi/(2*n)))**2)
        np.testing.assert_allclose(.02*f@f,1)
        x=np.arange(901)*.04
        t=transfer(x,k)
        np.testing.assert_allclose(t,np.exp(1800j*np.arcsin(.02*k)),atol=1e-10)


    def test_staggered_waves(self):
        # Build Hz from the forward electric difference in the Yee update.
        w,k=.04,11.
        l,r=1+.3j,.08j
        e=l+r
        t=np.exp(2j*np.arcsin(.02*k))
        h=-.299792458*.036*(l/t+r*t-e)/(.04*(1-np.exp(1j*w)))
        np.testing.assert_allclose(waves(e,h,w,k),(l,r),atol=1e-13)

    def test_control_gates(self):
        import json
        from unittest.mock import patch
        from scripts import review_metric_straight as check
        pred=json.loads(check.m.FORECAST.read_bytes())["phase_modulus"]
        def fixture(nm):
            data=np.ones((5,3,2,2),complex)
            data[:,:,:,0]=np.exp(1j*np.array(pred[str(nm)][0]))[:,None,None]
            data[:,2,1]=0
            if nm==30:
                data[2,1,0,0]*=1.01
                data[4,0,0,0]*=np.exp(.006j)
            return {},data
        with patch.object(check,"reduce",fixture):
            result=check.review()
        np.testing.assert_array_equal(result["phase_pass"],[1,1,1,1,0])
        np.testing.assert_array_equal(result["ratio_pass"],[1,1,0,1,1])
