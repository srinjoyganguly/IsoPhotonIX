import unittest
import numpy as np
from scripts.measure_grating_xz_meep import gauge_projection
from scripts.qualify_grating_xz_meep import compare


class IndependentGratingReadoutTests(unittest.TestCase):
    def test_signed_flux_overlap_recovers_both_directions_with_arbitrary_phasors(self):
        weights=np.array([.25,.5,.25]);electric=np.array([1.,2.,1.])
        magnetic=-2.25*electric
        norm=np.sqrt(-.5*np.sum(weights*electric*magnetic))
        electric,magnetic=electric/norm,magnetic/norm
        forward,back=.45+.23j,-.17+.13j
        measured_e=(forward+back)*electric
        measured_h=(forward-back)*magnetic
        np.testing.assert_allclose(gauge_projection(measured_e,measured_h,electric,magnetic,weights),
                                   [forward,back],rtol=1e-14,atol=1e-14)

    def test_wrapped_comparison_preserves_weak_return_mask_and_failed_bins(self):
        phase_names=('t','r','interior_t','interior_r')
        values={k:np.ones(2) for k in ('T','R','up','down','left_net','right_net','imbalance')}
        left={'values':{**values,**{k:np.exp(1j*np.array([np.pi-.01,.11])) for k in phase_names}},
              'valid':np.ones(2,dtype=bool),'phase':{k:np.array([True,True]) for k in phase_names}}
        right={'values':{**values,**{k:np.exp(1j*np.array([-np.pi+.01,0.])) for k in phase_names}},
               'valid':np.ones(2,dtype=bool),'phase':{k:np.array([k!='r',True]) for k in phase_names}}
        result=compare(left,right)
        np.testing.assert_allclose(result['t']['signed_difference'],[-.02,.11])
        np.testing.assert_array_equal(result['t']['passes'],[True,False])
        np.testing.assert_array_equal(result['r']['joint_valid'],[False,True])
