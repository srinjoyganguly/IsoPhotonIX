"""Geometry, sampled occupancy, safe exports and the user-visible mask-to-project API."""
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr

from fastapi.testclient import TestClient
from backend.app import app
from backend.etch_profile import build_profile,example_profile,prepare_profile,recipe_from_import
from backend.project import normalize_project
from isophotonix.cli import main


class EtchedProfileTests(unittest.TestCase):
    def test_signed_sidewalls_and_partial_or_full_retention(self):
        baseline=example_profile()
        for angle in (-12,0,15):
            for depth in (.25,.4):
                design=build_profile({**baseline,'sidewall_angle_deg':angle,'etch_depth_um':depth})
                g,report=design['geometry'],design['report']
                dx=2*depth*math.tan(math.radians(angle))
                row=report['rails'][0];self.assertAlmostEqual(row['base_width_um']-row['top_width_um'],dx)
                only=g['objects'][-1];v=only['vertices']
                shoelace=.5*abs(sum(p['x']*q['y']-q['x']*p['y'] for p,q in zip(v,v[1:]+v[:1])))
                area=shoelace+(baseline['film_height_um']-depth)*baseline['wafer_width_um']
                self.assertAlmostEqual(report['retained_volume_um3'],area*baseline['length_um'])
                self.assertEqual([o['kind'] for o in g['objects']],['polygon'] if depth==.4 else ['box','polygon'])

    def test_refuse_geometrically_collapsed_masks_or_invalid_materials(self):
        base=example_profile()
        cases=[({'sidewall_angle_deg':-60},'pinch'),({'etch_depth_um':.5},'exceed'),
            ({'wafer_width_um':.7},'wafer'),({'material':{**base['material'],'k':.01}},'lossless'),
            ({'rails':[{'center_um':-.3,'mask_width_um':.49},{'center_um':.3,'mask_width_um':.49}]},'gap'),
            ({'side_bias_um':-.4},'pinch'),({'etch_depth_um':.3998},'1 nm')]
        for params,message in cases:
            with self.subTest(params=params),self.assertRaisesRegex(ValueError,message):build_profile({**base,**params})

    def test_project_contains_real_polygon_grid_budget_and_explicit_route(self):
        r=prepare_profile({'recipe':example_profile(),'target':'meep/cpu','resolution':32})
        cfg=normalize_project(r['project']).compile().model_dump()
        self.assertEqual(cfg['geometry'],r['geometry']);self.assertEqual((cfg['solver'],cfg['device']),('meep','cpu'))
        self.assertAlmostEqual(cfg['field_probe_um']['z'],.45)
        self.assertEqual(r['report']['design_grid']['grid_xyz'],[112,80,128])
        self.assertFalse(r['report']['design_grid']['within_eight_percent'])
        self.assertIsNone(r['mask_provenance'])
        for bad in [{'target':'fdtdx/gpu'},{'target':None},{'process':{}},{'top_cell':'TOP'}]:
            with self.assertRaises(ValueError):prepare_profile({'recipe':example_profile(),'target':'meep/cpu',**bad})

    def test_nonrectangular_void_and_staggered_ends_refused(self):
        corners=[{'x':-1,'y':-.25},{'x':1,'y':-.25},{'x':1,'y':.25},{'x':-1,'y':.25}]
        shape={'kind':'polygon','rotation_deg':0,'size':{'x':2,'y':.5},'position':{'x':0,'y':0},'vertices':corners}
        p=example_profile();layer={'material':p['material'],'z_min_um':0.,'z_max_um':.4,'layer':1,'datatype':0}
        for objects in [[{**shape,'holes':[corners]}],[{**shape,'vertices':corners[:-1]+[{'x':-.5,'y':.2}]}],
                        [shape,{**shape,'position':{'x':.1,'y':.5}}]]:
            with self.subTest(objects=objects),self.assertRaises(ValueError):
                recipe_from_import({'process':{'layers':[layer]},'geometry':{'objects':objects},'report':{}},p)

    def test_normal_api_prepares_without_submitting_jobs(self):
        c=TestClient(app)
        e=c.get('/api/fabrication/etch-profile/example');e.raise_for_status()
        p=c.post('/api/fabrication/etch-profile',json={'recipe':e.json(),'target':'meep/cpu'})
        p.raise_for_status();self.assertEqual(p.json()['project']['studies'][0]['id'],'field-1')
        self.assertNotIn('job',p.json());self.assertEqual(c.post('/api/fabrication/etch-profile',content='{}').status_code,415)
        self.assertEqual(c.post('/api/fabrication/etch-profile',json={'recipe':e.json()}).status_code,422)

    def test_cli_new_files_no_partial_publication_or_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);sample=folder/'recipe.json';project=folder/'chip.json';record=folder/'fabrication.json'
            self.assertEqual(main(['fabricate','example','-o',str(sample)]),0)
            cmd=['fabricate','build',str(sample),'--target','meep/cpu','-o',str(project),'--record',str(record)]
            record.write_text('keep me')
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main(cmd)
            self.assertEqual(record.read_text(),'keep me');self.assertFalse(project.exists())
            record.unlink();self.assertEqual(main(cmd),0);cfg=normalize_project(json.loads(project.read_bytes())).compile()
            self.assertEqual(cfg.solver,'meep');self.assertEqual(json.loads(record.read_bytes())['report']['propagation_axis'],'+z')
            before=(project.read_bytes(),record.read_bytes())
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main(cmd)
            self.assertEqual(before,(project.read_bytes(),record.read_bytes()))
            self.assertFalse(list(folder.glob('.isophotonix-etch-*')))
