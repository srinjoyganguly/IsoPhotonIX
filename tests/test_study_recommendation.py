import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import app
from backend.project import canonical_bytes, new_project, normalize_project
from backend.study_recommendation import FACTORIES, ROUTES, recommend

ROOT=Path(__file__).resolve().parents[1]


class MeasurementRecommendationTests(unittest.TestCase):
    def test_saved_models_use_the_actual_compiler_without_execution(self):
        client=TestClient(app)
        with patch('backend.capabilities._probe',side_effect=AssertionError('hardware probe')),patch('backend.ports_capabilities._probe',side_effect=AssertionError('modal probe')):
            for kind,factory in FACTORIES.items():
                with self.subTest(kind=kind):
                    native=factory()
                    original=normalize_project(native.model_dump() if hasattr(native,'model_dump') else native)
                    body=original.model_dump();before=canonical_bytes(body)
                    quantity=next(q for q,types in ROUTES.items() if kind in types)
                    response=client.post('/api/projects/recommend',params={'quantity':quantity},json=body)
                    self.assertEqual(response.status_code,200,response.text)
                    first=response.json()['routes'][0]
                    self.assertFalse(response.json()['solver_started']);self.assertEqual(first['status'],'saved-admitted')
                    self.assertEqual(first['study_id'],original.studies[0].id)
                    self.assertEqual(first['target']['device'],original.compile().device);self.assertTrue(first['facts'])
                    self.assertEqual(canonical_bytes(original.model_dump()),before)
                    self.assertEqual(next(t for t in recommend(new_project('User design',original.geometry),quantity)['routes'] if t['study_type']==kind)['target'],None)

    def test_imported_native_and_invalidated_modal_scene_remain_distinct(self):
        historical=normalize_project(json.loads((ROOT/'examples/finite-waveguide-3d.json').read_bytes()))
        rows=recommend(historical,'fields')['routes']
        self.assertEqual((rows[0]['study_type'],rows[0]['study_id']),('waveguide-3d','guide-1'))
        gap=normalize_project(json.loads((ROOT/'examples/ports3d-gap.json').read_bytes()))
        a=recommend(gap,'guided-transfer')['routes'][0]
        self.assertIn('Physical gap',a['facts'][1])
        changed=gap.model_dump()
        right=next(o for o in changed['geometry']['objects'] if o['id']=='core-right');right['size']['y']*=1.15
        row=next(r for r in recommend(normalize_project(changed),'guided-transfer')['routes'] if r['study_id']=='ports-1')
        self.assertEqual(row['status'],'saved-needs-edit');self.assertIn('equal width',row['reason'])
        foreign=recommend(gap,'free-space')['routes'][0]
        self.assertEqual(foreign['status'],'preview-rejected');self.assertIn('empty homogeneous bench',foreign['reason'])

    def test_empty_scene_proposes_feasible_plane_positions_and_unmeasured_static_permittivity(self):
        p=new_project('Empty bench')
        hint=recommend(p,'free-space')['routes'][0]
        self.assertEqual(hint['status'],'configure');self.assertIsNone(hint['target'])
        self.assertEqual(hint['bindings']['distances_um'],[0,p.geometry['domain']['z']/2,p.geometry['domain']['z']])
        self.assertEqual(recommend(p,'guided-modes')['routes'][0]['status'],'preview-rejected')
        self.assertEqual(recommend(p,'guided-transfer')['solid_count'],0)
        self.assertTrue(all(r['status']=='preview-rejected' for r in recommend(p,'guided-transfer')['routes']))
        self.assertEqual(recommend(p,'capacitance')['routes'][0]['status'],'configure')
        self.assertEqual(p.studies,[])

    def test_new_modal_binds_arbitrarily_named_physical_rails(self):
        p=normalize_project(json.loads((ROOT/'examples/ports3d-gap.json').read_bytes()))
        g=copy.deepcopy(p.geometry)
        for o in g['objects']:o['id']={'core':'west','core-right':'east'}.get(o['id'],o['id'])
        r=recommend(new_project('Custom rails',g),'guided-transfer')['routes'][0]
        self.assertEqual(r['status'],'configure')
        self.assertEqual(r['bindings']['core_object_ids'],['west','east']);self.assertIsNone(r['target'])

    def test_finite_substrate_and_planar_terminal_roles_follow_faces(self):
        original=normalize_project(json.loads((ROOT/'examples/finite-waveguide-3d.json').read_bytes()))
        scene=copy.deepcopy(original.geometry)
        for o in scene['objects']:o['id']={'core':'upper-rail','substrate':'oxide-bed'}[o['id']]
        finite=next(r for r in recommend(new_project('Renamed substrate',scene),'guided-transfer')['routes'] if r['form']=='modal')
        self.assertEqual(finite['bindings'],{'core_object_ids':['upper-rail'],'substrate_object_id':'oxide-bed'})
        scene=FACTORIES['beamz-planar']().geometry
        scene=copy.deepcopy(scene);scene['objects'].reverse()
        for o in scene['objects']:o['id']='named-'+o['id']
        planar=next(r for r in recommend(new_project('Renamed pulse circuit',scene),'guided-transfer')['routes'] if r['form']=='beamz')
        self.assertEqual(planar['status'],'configure')
        self.assertEqual(planar['bindings'],{'input_core_object_id':'named-launch','output_core_object_id':'named-receive'})

    def test_only_the_chosen_native_modal_target_is_probed(self):
        with patch('backend.app.port_capabilities',return_value={'targets':[{'available':True}]}) as probe:
            c=TestClient(app);r=c.get('/api/ports3d/target?solver=meep&device=cpu')
            self.assertEqual(r.status_code,200);probe.assert_called_once_with(False,target=('meep','cpu'))
            self.assertEqual(c.get('/api/ports3d/target?solver=meep&device=gpu').status_code,422)
            self.assertEqual(probe.call_count,1)
