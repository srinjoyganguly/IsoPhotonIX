"""Check passive-pole optimization, frozen holdout isolation and independent extrapolation limits."""
import copy
import json
from pathlib import Path
import unittest

import numpy as np

from backend.geometry_draft import evaluate_material
from backend.material_fit import FitLimits
from backend.material_fit_refinement import fit_table_refined, _TrainingProblem, _sensitivity

ROOT=Path(__file__).resolve().parents[1]


def control(count=17):
    waves=np.linspace(.65,1.2,count)
    f=1./waves
    # Analytical one-oscillator material in the canonical exp(-i omega t) convention.
    eps=2.3+1.71*2.24**2/(2.24**2-f**2-1j*.112*f)
    index=np.sqrt(eps)
    return {'name':'Analytical material','source':'Unit-test passive oscillator','wavelength_um':waves.tolist(),
            'n':index.real.tolist(),'k':index.imag.tolist()}


class MaterialRefinementTests(unittest.TestCase):
    def test_single_pole_recovers_independent_complex_response_and_is_passive(self):
        t=control()
        result=fit_table_refined({'table':t,'weighting':'absolute-and-relative','max_poles':1})
        ref=result['refinement']
        self.assertTrue(result['qualified']);self.assertTrue(ref['local_identifiability_gate'])
        self.assertLess(ref['largest_pole_imaginary_frequency_per_um'],0.)
        self.assertGreater(ref['minimum_imaginary_epsilon_in_band'],0.)
        self.assertLessEqual(result['weighted_training_sum_squares'],ref['initial_dictionary_training_sum_squares'])
        for w in (.696,.753,.881,1.064):
            f=1/w;exact=np.sqrt(2.3+1.71*2.24**2/(2.24**2-f*f-1j*.112*f))
            actual=evaluate_material(result['material'],w)
            self.assertLess(abs(complex(actual['n'],actual['k'])-exact),1e-7)
        self.assertEqual(result['method'],'continuous-variable-projection')

    def test_changing_only_held_out_values_cannot_select_different_coefficients(self):
        t=control();alternate=copy.deepcopy(t)
        for i in range(1,len(t['n'])-1,3):
            alternate['n'][i]+=.19;alternate['k'][i]+=.03
        def fit(table):return fit_table_refined({'table':table,'max_poles':1})
        a,b=fit(t),fit(alternate)
        self.assertTrue(a['qualified']);self.assertFalse(b['qualified'])
        for name in ('epsilon_inf','poles'):self.assertEqual(a['material'][name],b['material'][name])
        self.assertEqual(a['weighted_training_sum_squares'],b['weighted_training_sum_squares'])
        self.assertEqual(a['refinement'],b['refinement'])
        self.assertNotEqual(a['table_sha256'],b['table_sha256'])

    def test_native_unit_range_and_positive_bounds(self):
        orig=control()
        with self.assertRaisesRegex(ValueError,'No supported continuous pole'):
            fit_table_refined({'table':{**orig,'wavelength_um':np.linspace(.2,.4,len(orig['n'])).tolist()}})
        with self.assertRaises(ValueError):fit_table_refined({'table':orig,'max_poles':0})
        with self.assertRaises(ValueError):fit_table_refined({'table':{**orig,'k':[-.1]*len(orig['k'])}})

    def test_native_damping_floor_is_an_active_nonidentifiable_boundary(self):
        w=np.linspace(2.4,4,15);n=np.full(15,2.);k=np.full(15,.01)
        p=_TrainingProblem(w,n,k,FitLimits(),'absolute')
        r=.7;fraction=.0001/r
        z=(np.log([r,fraction])-p.log0)/p.span
        diagnostics=_sensitivity(p,z,np.array([2.,1.]))
        self.assertTrue(diagnostics['active_bound']);self.assertFalse(diagnostics['local_identifiability_gate'])

    def test_unresolved_absorption_has_only_an_absolute_gate(self):
        t=control();t['n']=[1.5]*len(t['n']);t['k']=[0.]*len(t['k'])
        a=fit_table_refined({'table':t,'max_poles':1})
        self.assertIsNone(a['checks']['relative_k']);self.assertIsNone(a['held_out_errors']['max_relative_k'])
        self.assertTrue(a['checks']['passivity']);self.assertFalse(a['refinement']['local_identifiability_gate'])

    def test_weighting_and_source_identity_preserve_distinct_materials(self):
        table=json.loads((ROOT/'examples/material-fit/silicon-295K.json').read_bytes())
        args={'table':table,'max_poles':1}
        a=fit_table_refined({**args,'weighting':'absolute'});b=fit_table_refined({**args,'weighting':'absolute-and-relative'})
        self.assertEqual(a['table_sha256'],b['table_sha256'])
        self.assertNotEqual(a['material']['poles'],b['material']['poles'])
        self.assertNotEqual(a['material']['id'],b['material']['id'])
