import copy
import unittest

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend.parameter_sweep import preview, sweep_plan
from backend.periodic_project import example_periodic_project
from backend.ports3d import example_ports3d
from backend.project import normalize_project
from backend.sweep_api import sweep_router


class ParameterSweepTests(unittest.TestCase):
    def setUp(self):
        self.project = example_periodic_project('tm').model_dump()
        self.study = self.project['studies'][0]['id']
        self.axes = [{'parameter':'incidence_deg','values':[0.,8.]},
                     {'parameter':'size.x','objects':['layer-1'],'values':[.49,.519]}]

    def plan(self, axes):
        return sweep_plan({'project':self.project,'axes':axes}, self.study)

    def test_physical_cartesian_plan_and_stable_hashes(self):
        original = copy.deepcopy(self.project)
        a = self.plan(self.axes)
        self.assertEqual(original,self.project)
        self.assertEqual(a,self.plan(self.axes))
        self.assertEqual([c['coordinates'] for c in a['cases']], [[0,.49],[0,.519],[8,.49],[8,.519]])
        self.assertEqual(len(set(c['config_sha256'] for c in a['cases'])),4)
        self.assertNotIn('project', preview(a)['cases'][0])
        self.assertEqual([v['unit'] for v in a['axes']],['degrees','µm'])
        for c in a['cases']:
            compiled=normalize_project(c['project']).compile(self.study)
            self.assertEqual(c['coordinates'][0],compiled.incidence_deg)
            self.assertAlmostEqual(c['coordinates'][1],compiled.period_um*compiled.layers[0].fill)
            self.assertEqual(compiled.device,'cpu')

    def test_invalid_plans_refused_before_any_submission(self):
        invalid=[
            [{'parameter':'half_orders','values':[15,19.5]}], [{'parameter':'incidence_deg','values':[True,2]}],
            [{'parameter':'incidence_deg','values':[float('inf'),2]}], [{'parameter':'incidence_deg','values':[0,'8']}],
            [{'parameter':'incidence_deg','values':[0,0]}], [self.axes[0],self.axes[0]],
            [{'parameter':'size.x','objects':['absent'],'values':[.49,.519]}],
            [{'parameter':'device','values':[1,2]}], [{'parameter':'wavelength_um','values':[1,2]}],
            [self.axes[0],{'parameter':'size.x','objects':['layer-1'],'values':[.49,4.]}],
            [{'parameter':'incidence_deg','values':list(range(5))},{'parameter':'half_orders','values':list(range(5,10))}]]
        for axes in invalid:
            with self.subTest(axes=axes),self.assertRaises(ValueError):
                self.plan(axes)
        app=FastAPI()
        def forbidden(*a,**k):
            self.fail('An invalid later configuration was admitted.')
        app.include_router(sweep_router(None,forbidden,None))
        res=TestClient(app).post('/api/projects/'+self.study+'/sweep/queue?request_id=00000000-0000-4000-8000-000000000000',json={'project':self.project,'axes':invalid[-2]})
        self.assertEqual(res.status_code,422)

    def test_partial_submission_keeps_a_stable_identity_for_retry(self):
        app=FastAPI()
        accepted={}
        paused=[True]
        def submit(config,snapshot,*,queue_options,sweep_request):
            i=sweep_request['index']
            if i==1 and paused[0]:raise HTTPException(409,'Queue is full.')
            key=(sweep_request['request_id'],sweep_request['plan_sha256'],i)
            return accepted.setdefault(key,{'id':f'case-{len(accepted)}','status':'queued'})
        app.include_router(sweep_router(None,submit,None))
        client=TestClient(app)
        route='/api/projects/'+self.study+'/sweep/queue?request_id=00000000-0000-4000-8000-000000000000'
        body={'project':self.project,'axes':self.axes}
        first=client.post(route,json=body).json()
        self.assertFalse(first['fully_submitted']);self.assertEqual(first['error'],'Queue is full.')
        paused[0]=False
        second=client.post(route,json=body).json()
        self.assertTrue(second['fully_submitted']);self.assertEqual(len(accepted),4)
        self.assertEqual(first['jobs'],second['jobs'][:1])

    def test_coupled_width_enforces_both_port_profiles(self):
        original=normalize_project(example_ports3d('gap').model_dump()).model_dump()
        study=original['studies'][0]['id']
        ids=original['studies'][0]['settings']['core_object_ids']
        axes=[{'parameter':'size.y','objects':ids,'values':[.625,.75]}]
        self.assertEqual(len(sweep_plan({'project':original,'axes':axes},study)['cases']),2)
        axes[0]['objects']=ids[:1]
        with self.assertRaisesRegex(ValueError,'equal width'):
            sweep_plan({'project':original,'axes':axes},study)
