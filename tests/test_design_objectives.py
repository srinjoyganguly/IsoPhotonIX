import unittest

from backend.design_objectives import analyze, exact_interval
from backend.parameter_sweep import preview, sweep_plan
from backend.periodic_project import example_periodic_project


def recorded(sampling, powers):
    rows=[]
    for i,power in enumerate(powers):
        samples=[{'wavelength_um':w,'power':p,'valid':p is not None} for w,p in zip((1.5,1.6),power)]
        rows.append({'index':i,'coordinates':[i],'config_sha256':str(i),'job_id':'job-'+str(i),
                     'status':'completed','channel':'T order -1','samples':samples})
    return {'count':len(rows),'axes':[{'parameter':'incidence_deg','objects':[],'values':list(range(len(rows))),'unit':'degrees'}],
            'fully_submitted':True,'request_id':'case','plan_sha256':'plan','sampling':{'kind':sampling},
            'solver':'fourier-modal','device':'cpu','cases':rows}


class DesignObjectiveTests(unittest.TestCase):
    def test_band_objectives_masks_and_no_distribution_for_cartesian_grid(self):
        raw=recorded('cartesian',[[.1,.6],[.4,.3],[.2,.25]])
        maximum=analyze(raw)
        self.assertEqual(maximum['best_measured']['index'],1)
        self.assertEqual(maximum['best_measured']['limiting_wavelength_um'],1.6)
        self.assertEqual(maximum['refined_axes'][0]['values'],[.5,1,1.5])
        self.assertIsNone(maximum['process_uncertainty'])
        self.assertEqual(analyze(raw,'minimize-maximum')['best_measured']['index'],2)
        raw['cases'][1]['samples'][0]['valid']=False
        masked=analyze(raw)
        self.assertEqual(masked['unresolved'],1)
        self.assertIsNone(masked['refined_axes'])
        self.assertNotIn(1,masked['ranked_case_indices'])
        raw['cases'][2]['samples'][0]['wavelength_um']=1.49
        with self.assertRaisesRegex(ValueError,'identical native wavelength'):
            analyze(raw)

    def test_binomial_boundaries_and_unresolved_conservative_interval(self):
        self.assertAlmostEqual(exact_interval(32,32)[0],.025**(1/32),places=14)
        self.assertEqual(exact_interval(32,32)[1],1)
        self.assertAlmostEqual(exact_interval(0,32)[1],1-.025**(1/32),places=14)
        self.assertAlmostEqual(exact_interval(4,8)[0],.15701277048705797,places=13)
        raw=recorded('independent-uniform',[[.31,.6],[.01,.3],[.4,None],[.5,.9]])
        estimate=analyze(raw)['process_uncertainty']
        self.assertIsNone(estimate['point_estimate'])
        self.assertEqual(estimate['realized_fraction_bounds'],[.5,.75])
        self.assertEqual(estimate['confidence_interval'],[exact_interval(2,4)[0],exact_interval(3,4)[1]])
        raw['cases'][2]['status']='running'
        self.assertIsNone(analyze(raw)['process_uncertainty'])

    def test_seeded_trials_are_stable_compiled_and_clamped_by_the_original_contract(self):
        p=example_periodic_project('tm').model_dump();study=p['studies'][0]['id']
        axes=[{'parameter':'size.x','objects':['layer-1'],'values':[.447,.453]},
              {'parameter':'size.x','objects':['layer-2'],'values':[1.395,1.405]}]
        def build(seed):return preview(sweep_plan({'project':p,'axes':axes,'sampling':{'count':8,'seed':seed}},study))
        a,b=build(416550),build(416551)
        self.assertEqual(a,build(416550));self.assertNotEqual(a['plan_sha256'],b['plan_sha256'])
        self.assertEqual(len(set(r['config_sha256'] for r in a['cases'])),8)
        for case in a['cases']:
            self.assertTrue(all(bound['values'][0]<=v<=bound['values'][1] for v,bound in zip(case['coordinates'],axes)))
        self.assertAlmostEqual(a['cases'][0]['coordinates'][0],.45084014917908233)
        for changes in ({'count':3,'seed':1},{'count':400,'seed':1},{'count':4,'seed':-1},{'count':4,'seed':1.25}):
            with self.assertRaises(ValueError):sweep_plan({'project':p,'axes':axes,'sampling':changes},study)
        with self.assertRaises(ValueError):
            sweep_plan({'project':p,'axes':[{'parameter':'half_orders','values':[15,16]}],'sampling':{'count':4,'seed':1}},study)
