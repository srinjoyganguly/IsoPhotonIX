import copy
import unittest

import numpy as np

from backend.periodic import PeriodicTE, example_periodic, solve_periodic


class PeriodicTETests(unittest.TestCase):
    def setUp(self):
        self.case=example_periodic().model_dump()
        self.case.update(half_orders=7,wavelength_um=[1.55])

    def test_uniform_film_oblique_both_exterior_indices(self):
        self.case.update(incidence_deg=28.,bottom_index=1.7,layers=[dict(thickness_um=.34,ridge_index=2.1,groove_index=2.1,fill=.53)])
        row=solve_periodic(self.case)['samples'][0]
        tangential=1.44*np.sin(np.deg2rad(28))
        q0,q1,q2=np.sqrt(np.array([1.44,2.1,1.7])**2-tangential**2)
        r01=(q0-q1)/(q0+q1);r12=(q1-q2)/(q1+q2)
        phase=np.exp(2j*np.pi*q1*.34/1.55)
        r=(r01+r12*phase**2)/(1+r01*r12*phase**2)
        t=(1+r01)*(1+r12)*phase/(1+r01*r12*phase**2)
        self.assertAlmostEqual(complex(row['r_real'][7],row['r_imag'][7]),r,places=12)
        self.assertAlmostEqual(complex(row['t_real'][7],row['t_imag'][7]),t,places=12)
        self.assertAlmostEqual(row['R']+row['T'],1,places=13)

    def test_translation_order_phase_and_lossless_power(self):
        self.case.update(period_um=2.5,top_index=1.,bottom_index=1.,
                         layers=[dict(thickness_um=.3,ridge_index=2.2,groove_index=1.,fill=.4)])
        a=solve_periodic(self.case)
        self.case['layers'][0]['centre_fraction']=.21
        b=solve_periodic(self.case)
        orders=np.array(a['orders'])
        for k in ('r','t'):
            def vector(result):
                row=result['samples'][0]
                return np.array(row[k+'_real'])+1j*np.array(row[k+'_imag'])
            np.testing.assert_allclose(vector(b),vector(a)*np.exp(-2j*np.pi*.21*orders),atol=2e-12)
        s=a['samples'][0]
        self.assertEqual(sum(s['propagating_t']),3)
        self.assertAlmostEqual(s['order_T'][6],s['order_T'][8],places=12)
        self.assertLess(s['lossless_balance_error'],1e-12)

    def test_uniform_host_at_different_thicknesses(self):
        for layer in self.case['layers']:
            layer['groove_index']=layer['ridge_index']=1.44
        row=solve_periodic(self.case)['samples'][0]
        self.assertLess(row['R'],1e-26)
        expected=np.exp(2j*np.pi*1.44*.26/1.55)
        self.assertAlmostEqual(complex(row['t_real'][7],row['t_imag'][7]),expected,places=12)

    def test_cutoff_is_recorded_at_its_own_wavelength(self):
        self.case.update(period_um=1.55,top_index=1.,bottom_index=1.,wavelength_um=[1.50,1.55,1.60])
        out=solve_periodic(self.case)
        self.assertEqual([r['valid'] for r in out['samples']],[True,False,True])
        self.assertIn('cutoff',out['samples'][1]['reason'])

    def test_bounds_and_explicit_hardware(self):
        for key,value in [('half_orders',0),('half_orders',True),('device','auto'),('wavelength_um',[1.6,1.5]),
                          ('incidence_deg',90.),('period_um',float('nan'))]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                PeriodicTE.model_validate({**self.case,key:value})
        with self.assertRaisesRegex(ValueError,'propagating'):
            PeriodicTE.model_validate({**self.case,'period_um':10.,'half_orders':1})

