"""Physics checks for native isotropic ADE input and staggered finite-field probes without starting a solver."""
import unittest
from copy import deepcopy
import numpy as np
from backend.adapters.fdtdx_dispersive_layout import coefficient_table,label_models,probe_stencil
from backend.causal_layout import example_causal_layout
from backend.layout_grid import layout_spec,rasterize


class FiniteFdtdxLorentzTests(unittest.TestCase):
    def setUp(self):
        self.cfg={**example_causal_layout().model_dump(),'solver':'fdtdx','device':'cpu'}

    def test_multiple_object_labels_and_oscillators(self):
        second=self.cfg['geometry']['materials'][1]
        second['poles'].append({'resonance_per_um':.65,'gamma_per_um':.10,'delta_epsilon':.075})
        models=label_models(self.cfg);a=coefficient_table(models,8e-17)
        self.assertEqual(a.shape,(3,2,3))
        np.testing.assert_array_equal(a[0],0)
        np.testing.assert_array_equal(a[1,1],0)
        self.assertTrue(a[2,1,2]>0)
        self.assertNotEqual(a[1,0,2],a[2,0,2])
        for label,(_,poles) in enumerate(models):
            for row,pole in zip(a[label],poles):
                delta=pole['delta_epsilon']
                self.assertAlmostEqual(row[2]/(1-row[0]-row[1]),delta,places=11)

    def test_probe_exact_for_independent_affine_fields_on_all_three_yee_components(self):
        shape=(30,26,25);res=16;probe={'x':-.317,'y':.173,'z':.092}
        ids,weights=probe_stencil(shape,res,probe)
        self.assertEqual(ids.shape,(3,8,3));np.testing.assert_allclose(weights.sum(axis=1),1)
        X=np.array([probe[k] for k in 'xyz']);grad=np.array([[1.,2.,-3.],[-4.,.5,1.3],[.3,1.,1.]])
        for k in range(3):
            coordinate=(ids[k]+.5*np.eye(3)[k]-np.array(shape)/2)/res
            np.testing.assert_allclose(weights[k]@(coordinate@grad[k]+k),X@grad[k]+k)
        with self.assertRaisesRegex(ValueError,'crosses'):
            probe_stencil(shape,res,{'x':1.7,'y':0,'z':0})

    def test_device_specific_admission_and_exact_material_labels(self):
        for device in ('cpu','gpu'):
            cfg={**self.cfg,'device':device}
            s,_,eps,labels=rasterize(cfg,include_labels=True)
            self.assertTrue(s['native_lorentz'])
            self.assertGreater(s['planning_memory_mib'],0)
            self.assertEqual(set(np.unique(labels)),{0,1,2})
            self.assertEqual(np.unique(eps[labels==1]).item(),np.unique(eps[labels==2]).item())
        for edit in ({'field_probe_um':None},{'interface_sampling':'yee-average'}):
            with self.assertRaises(ValueError):layout_spec({**self.cfg,**edit})
        bad=deepcopy(self.cfg);bad['geometry']['materials'][0]['model']='uniaxial'
        with self.assertRaises(ValueError):label_models(bad)

    def test_undersampled_oscillator_cannot_enter_native_recurrence(self):
        with self.assertRaisesRegex(ValueError,'time grid'):
            coefficient_table([(1.,[{'resonance_per_um':30.,'gamma_per_um':.1,'delta_epsilon':1.}])],1e-15)
