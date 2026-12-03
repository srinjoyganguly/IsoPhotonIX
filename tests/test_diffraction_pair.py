"""Pass and fail controls for the registered same-cell, signed-order comparison."""
from copy import deepcopy
import math
import unittest
import numpy as np

from backend.diffraction_pair import IncompatiblePair, compare_arrays, require_same_cell


def cell():
    return dict(period_um=2.,top_index=1.,bottom_index=1.,incidence_deg=0., layers=[
        dict(thickness_um=.25,ridge_index=2.,groove_index=1.,fill=.4,centre_fraction=.4),
        dict(thickness_um=.25,ridge_index=1.5,groove_index=1.5,fill=.3,centre_fraction=.1)])


def measured(wavelengths, orders, amplitude, power, valid=None):
    shape=(len(wavelengths),len(orders))
    return dict(wavelength_um=np.asarray(wavelengths),orders=np.asarray(orders),
                valid_bin=np.asarray(valid or [True]*len(wavelengths)),
                r=np.full(shape,amplitude,complex),t=np.full(shape,amplitude,complex),
                power_r=np.full(shape,power,float),power_t=np.full(shape,power,float))


class SignedDiffractionPairTests(unittest.TestCase):
    def test_shared_dielectric_profile_including_uniform_film_and_periodic_seam(self):
        base=cell();other=deepcopy(base)
        original=other['layers'].pop()
        other['layers'].extend([{**original,'thickness_um':.1,'fill':1.,'groove_index':7.,'centre_fraction':-.4},
                                {**original,'thickness_um':.15,'fill':0.,'ridge_index':4.}])
        self.assertEqual(require_same_cell(base,other)['rear_depth_um'],.5)
        for key,new in [('top_index',1.4),('bottom_index',1.2),('incidence_deg',.1),('period_um',2.1)]:
            with self.subTest(key=key),self.assertRaisesRegex(IncompatiblePair,key):
                require_same_cell(base,{**other,key:new})
        for key,new in [('ridge_index',1.95),('centre_fraction',-.4),('fill',.41),('thickness_um',.251)]:
            changed=deepcopy(other);changed['layers'][0][key]=new
            with self.subTest(key=key),self.assertRaises(IncompatiblePair):
                require_same_cell(base,changed)
        equal=deepcopy(base)
        base['layers'][0]['centre_fraction']=.5
        equal['layers'][0]['centre_fraction']=-.5
        require_same_cell(base,equal)

    def test_signed_branch_wrap_scale_and_weak_floor(self):
        f=measured([1.5],[-1,0,1],.5*np.exp(1j*(math.pi-.02)),.25)
        d=measured([1.5],[-1,0,1],.6*np.exp(-1j*(math.pi-.03)),.36)
        c=require_same_cell(cell(),cell())
        order=compare_arrays(f,d,[None],[None],c)[0]['orders'][0]['t']
        self.assertEqual(order['status'],'resolved')
        self.assertAlmostEqual(order['power_delta'],.11)
        self.assertAlmostEqual(order['phase_delta_rad'],.05)
        self.assertAlmostEqual(order['magnitude_ratio'],1.2)
        self.assertAlmostEqual(order['amplitude_delta']['imag'],(d['t'][0,0]-f['t'][0,0]).imag)
        zero=compare_arrays(f,f,[None],[None],c)[0]['orders'][1]['r']
        self.assertEqual((zero['phase_delta_rad'],zero['power_delta'],zero['magnitude_ratio']),(0.,0.,1.))
        f['power_t'][0,1]=.01
        item=compare_arrays(f,d,[None],[None],c)[0]['orders'][1]['t']
        self.assertEqual(item['status'],'weak');self.assertIsNone(item['phase_delta_rad']);self.assertIsNone(item['magnitude_ratio'])
        self.assertAlmostEqual(item['power_delta'],.35)

    def test_unmatched_samples_missing_orders_and_source_masks(self):
        f=measured([1.,1.5,2.],[-2,-1,0,1,2],.5,.25,[True,False,True])
        g=measured([1.5,2.,2.5],[-1,0,1,2,3],.5,.25)
        c=require_same_cell(cell(),cell())
        rows=compare_arrays(f,g,[None,'Fourier grazing',None],[None]*3,c)
        self.assertEqual([s['status'] for s in rows],['missing-wavelength','masked','matched','missing-wavelength'])
        self.assertEqual(rows[1]['fourier']['reason'],'Fourier grazing')
        self.assertEqual(rows[1]['orders'],[])
        by_order={o['order']:o['t'] for o in rows[2]['orders']}
        self.assertEqual(by_order[-2]['status'],'missing-order');self.assertIsNone(by_order[-2]['fdfd'])
        self.assertEqual(by_order[2]['status'],'evanescent');self.assertIsNone(by_order[2]['phase_delta_rad'])
        self.assertEqual(by_order[1]['status'],'grazing')
        self.assertEqual(by_order[0]['status'],'resolved')
        g['wavelength_um']=np.array([1.500000000000001,2.000000000000001,2.5])
        with self.assertRaisesRegex(IncompatiblePair,'No identical native wavelengths'):
            compare_arrays(f,g,[None]*3,[None]*3,c)
