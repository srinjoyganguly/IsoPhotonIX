"""Manufactured geometry and staggered cross-link limits for ring angular diagnostics."""
import unittest
import numpy as np

try:
    from scripts.check_ring_wall_angular import ORDERS,assemble,proxy,scalar_values
except ModuleNotFoundError as exc:
    if exc.name!='scipy':raise
    raise unittest.SkipTest('The independent angular operator check requires the numerical SciPy environment.') from exc


class GeometryHarmonics(unittest.TestCase):
    def test_sine_and_cosine_select_expected_signed_fourier_component(self):
        # The analytic angular moment of 1 + 0.2 cos(q theta - phase) is 0.1 exp(+i phase).
        # Compact smooth radial weight avoids any sharp circular staircasing in this test.
        h=.02;u=(np.arange(350)-175)*h
        x,y=u[:,None],u[None,:];r=np.hypot(x,y);theta=np.arctan2(y,x)
        phase=-.71;m=24;radius=2.6
        fraction=np.maximum(0,1-((r-radius)/.16)**2)**3*(1+.2*np.cos(2*m*theta-phase))
        got=scalar_values(fraction,u,u,h,radius,.16,4)
        self.assertLess(abs(got[ORDERS.index(24)]-.1*np.exp(1j*phase)),.001)
        self.assertLess(max(abs(got[[0,2]])),2e-5)

    def test_independent_staggered_symmetric_action_and_coordinate_shift(self):
        h=.1;x=(np.arange(21)-10)*h;y=x.copy()
        d=-np.ones((21,21));links=np.zeros((4,21,21))
        # One asymmetric signed x–y link, with wraparound excluded, exercises both ordered edges.
        links[3,11,12]=.3
        A=assemble(d,d,links)
        ix=11*21+12;j=21*21+(11+1)*21+(12-1)
        self.assertEqual(A[ix,j],.3);self.assertEqual(A[j,ix],.3)
        response,error,_=proxy(d,d,links,A,x,y,h,.6,.14,3)
        self.assertLess(error,1e-13);self.assertGreater(abs(response),1e-6)

    def test_negative_offdiagonal_and_omitted_cross_terms_are_observable(self):
        h=.08;x=(np.arange(25)-12)*h;d=-np.ones((25,25))
        links=np.zeros((4,25,25));links[1,18,15]=-.55
        A=assemble(d,d,links)
        _,error,_=proxy(d,d,links,A,x,x,h,.52,.19,2)
        _,wrong_error,_=proxy(d,d,links*0,A,x,x,h,.52,.19,2)
        self.assertLess(error,1e-13);self.assertGreater(wrong_error,1e-3)
