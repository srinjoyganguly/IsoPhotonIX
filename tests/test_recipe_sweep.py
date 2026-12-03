import copy
import json
from pathlib import Path
import unittest

from backend.component_library import get_catalog
from backend.layout_study import example_layout
from backend.library_layout import apply_recipe_parameter, build_design, connect_ports, place_component
from backend.parameter_sweep import sweep_plan
from backend.project import normalize_project

ROOT = Path(__file__).resolve().parents[1]


class ComponentSweepTests(unittest.TestCase):
    def test_bound_modal_ids_and_generated_ports_remain_stable(self):
        document=json.loads((ROOT/'examples/parametric-gap.isophotonix.json').read_bytes())
        original=copy.deepcopy(document)
        study=document['studies'][0]['id']
        axes=[{'parameter':'component.width_um','objects':['strip-core','strip-core-right'],'values':[.625,.75]}]
        request={'project':document,'axes':axes}
        first=sweep_plan(request,study)
        self.assertEqual(first,sweep_plan(request,study))
        self.assertEqual(document,original)
        for case in first['cases']:
            width,=case['coordinates']
            p=normalize_project(case['project'])
            self.assertEqual([s['id'] for s in p.geometry['objects']],['core','core-right'])
            self.assertEqual([s['size']['y'] for s in p.geometry['objects']],[width,width])
            self.assertEqual([port['width_um'] for c in p.geometry['components'] for port in c['ports']],[width]*4)
            self.assertEqual(p.compile(study).geometry.objects[0].size.y,width)
            self.assertEqual(p.compile(study).gap_um,.25)

    def test_preserves_distinct_material_and_display_metadata_for_all_library_families(self):
        for f in get_catalog()['components']:
            if 'height_um' not in f['defaults']:continue
            with self.subTest(family=f['id']):
                scene=build_design(f['id'],material_id='silicon-reference')['geometry']
                instance=scene['components'][0]
                scene['objects'][0].update(visible=False,name='My member')
                before=[(o['id'],o['component_id'],o['material_id'],o['name'],o['visible']) for o in scene['objects']]
                apply_recipe_parameter(scene,instance['id'],'height_um',.35)
                self.assertEqual(before,[(o['id'],o['component_id'],o['material_id'],o['name'],o['visible']) for o in scene['objects']])
                self.assertEqual(instance['parameters']['height_um'],.35)

    def test_independent_geom_edits_and_topology_changes_are_refused(self):
        scene=build_design('strip')['geometry'];iid=scene['components'][0]['id']
        scene['objects'][0]['size']['y']+=.1
        with self.assertRaisesRegex(ValueError,'edited independently'):
            apply_recipe_parameter(scene,iid,'height_um',.35)
        family=next(c for c in get_catalog()['components'] if c['id']=='bragg')
        scene=build_design(family['id'])['geometry'];instance=scene['components'][0]
        with self.assertRaisesRegex(ValueError,'topology'):
            apply_recipe_parameter(scene,instance['id'],'periods',instance['parameters']['periods']+1)

    def test_joint_update_preserves_actual_port_alignment(self):
        left=build_design('strip',{'length_um':2},placement={'x':-1})
        right=place_component(left['geometry'],'strip',{'length_um':2},placement={'x':1})
        a,b=left['component']['id'],right['component']['id']
        scene=connect_ports(right['geometry'],a,'out',b,'in')['geometry']
        p=normalize_project(example_layout().model_dump()).model_dump()
        p['geometry']={**scene,'domain':{'x':8,'y':4,'z':3}}
        p['studies'][0]['settings']['source_um']={'x':-1,'y':0,'z':0}
        study=p['studies'][0]['id']
        axis={'parameter':'component.width_um','objects':[a],'values':[.5,.625]}
        with self.assertRaisesRegex(ValueError,'aligned port'):
            sweep_plan({'project':p,'axes':[axis]},study)
        axis['objects']=[a,b]
        self.assertEqual(len(sweep_plan({'project':p,'axes':[axis]},study)['cases']),2)
