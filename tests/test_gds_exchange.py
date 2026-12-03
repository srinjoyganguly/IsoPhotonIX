"""Process-aware, unit-preserving native exchange through the public SDK, CLI and HTTP routes."""
import base64
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient
from backend.app import app
from backend.geometry_draft import validate_geometry
from backend.library_layout import build_design,place_component
from backend.process_stack import canonical_sha,suggest_process,validate_hierarchy,validate_process
from backend.project import normalize_project
from backend.runtime import interpreter
from isophotonix.gds import import_gds,export_gds

ROOT=Path(__file__).resolve().parents[1]


class ProcessContract(unittest.TestCase):
    def test_explicit_mapping_and_project_schema_versions(self):
        g=build_design('strip')['geometry'];p=suggest_process(g)
        old=normalize_project(g).model_dump()
        self.assertNotIn('process',old)
        upgraded={**old,'schema_version':2,'process':p}
        self.assertEqual(normalize_project(upgraded).model_dump(),upgraded)
        with self.assertRaisesRegex(ValueError,'version 2'):normalize_project({**old,'process':p})
        for update in ({'layer':True},{'datatype':65536},{'z_max_um':p['layers'][0]['z_min_um']}):
            changed=copy.deepcopy(p);changed['layers'][0].update(update)
            with self.assertRaises(ValueError):validate_process(changed)
        duplicate=copy.deepcopy(p);duplicate['layers']*=2
        with self.assertRaisesRegex(ValueError,'one definition'):validate_process(duplicate)

    def test_nested_hierarchy_rejects_cycles_dangling_and_excessive_expansion(self):
        reference=dict(cell='leaf',origin=[0,0],rotation_rad=0,magnification=1,x_reflection=False)
        h=dict(schema='isophotonix-gds-hierarchy',schema_version=1,top_cell='root',precision_um=.001,
               cells=[dict(name='root',references=[reference],polygons=[]),
                      dict(name='leaf',references=[],polygons=[{'layer':1,'datatype':0,'points':[[0,0],[1,0],[0,1]]}])])
        validate_hierarchy(h)
        for target in ('unknown','root'):
            bad=copy.deepcopy(h);bad['cells'][0]['references'][0]['cell']=target
            with self.assertRaises(ValueError):validate_hierarchy(bad)


class GdsExchange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.python=os.environ.get('ISOPHOTONIX_GDS_PYTHON') or interpreter('fdtdx','gpu')
        if subprocess.run([cls.python,'-c','import gdstk'],capture_output=True).returncode:
            raise unittest.SkipTest('Requires the optional installed gdstk worker.')

    def test_plain_ring_hole_and_union_overlap(self):
        ring=build_design('ring_bus')['geometry'];stack=suggest_process(ring)
        with tempfile.TemporaryDirectory() as tmp:
            mask=Path(tmp)/'mask.gds';identity=Path(tmp)/'identity.json'
            report=export_gds(ring,stack,mask,sidecar_path=identity)
            self.assertAlmostEqual(report['unit_um'],1.)
            plain=import_gds(mask,stack)
            self.assertEqual(plain['geometry']['components'],[])
            self.assertTrue(all(a==0 for a in plain['report']['geometry_xor_area_um2'].values()))
            scene=plain['geometry']
            self.assertEqual({(s['size']['z'],s['material_id']) for s in scene['objects']},{(.22,'generic-core')})
            side=json.loads(identity.read_text())
            self.assertEqual(import_gds(mask,stack,sidecar=side)['geometry'],ring)
            side['geometry']['objects'][0]['position']['x']+=.08
            side['geometry_sha256']=canonical_sha(side['geometry'])
            with self.assertRaisesRegex(ValueError,'differ'):import_gds(mask,stack,sidecar=side)
            with self.assertRaises(FileExistsError):export_gds(ring,stack,mask)
        dual=place_component(build_design('strip')['geometry'],'strip',fit_domain=True)['geometry']
        with tempfile.TemporaryDirectory() as tmp:
            report=export_gds(dual,suggest_process(dual),Path(tmp)/'two.gds')
            self.assertEqual(report['layer_areas_um2'],{'1/0':4.})
            self.assertEqual(report['layer_summed_polygon_areas_um2'],{'1/0':8.})
            conflict=place_component(dual,'strip',material_id='silicon-reference',fit_domain=True)['geometry']
            with self.assertRaisesRegex(ValueError,'conflicting materials'):
                export_gds(conflict,suggest_process(conflict),Path(tmp)/'bad.gds')

    def test_foreign_hierarchy_clipped_hole_and_nonmicrometre_native_units(self):
        generator="""import gdstk,math,sys
lib=gdstk.Library(unit=1e-9,precision=1e-10)
leaf=lib.new_cell('SUB')
outer=gdstk.rectangle((-1000,-1000),(1000,1000))
hole=gdstk.rectangle((-400,-400),(400,400))
leaf.add(*gdstk.boolean(outer,hole,'not',precision=.1,layer=8,datatype=7))
mid=lib.new_cell('MID');mid.add(gdstk.Reference(leaf,origin=(1500,0),rotation=math.pi/2))
lib.new_cell('MAIN').add(gdstk.Reference(mid,origin=(2000,1000),x_reflection=True))
lib.write_gds(sys.argv[1])
"""
        stack=suggest_process(build_design('strip')['geometry']);stack['layers'][0].update(layer=8,datatype=7)
        with tempfile.TemporaryDirectory() as tmp:
            mask=Path(tmp)/'foreign.gds'
            subprocess.run([self.python,'-c',generator,str(mask)],check=True)
            rec=import_gds(mask,stack)
            self.assertAlmostEqual(rec['report']['unit_um'],.001)
            self.assertAlmostEqual(rec['report']['precision_um'],.0001)
            self.assertAlmostEqual(rec['report']['layer_areas_um2']['8/7'],3.36)
            self.assertEqual(rec['report']['geometry_xor_area_um2'],{'8/7':0})
            self.assertEqual(rec['report']['cell_count'],3)
            target=Path(tmp)/'back.gds'
            back=export_gds(rec['geometry'],stack,target,hierarchy=rec['hierarchy'])
            self.assertEqual(back['reference_count'],2)
            edited=copy.deepcopy(rec['geometry']);edited['objects'][0]['position']['x']+=.02
            edited['domain']['x']+=1.
            with self.assertRaisesRegex(ValueError,'differ'):export_gds(edited,stack,Path(tmp)/'bad.gds',hierarchy=rec['hierarchy'])

    def test_unsupported_labels_and_multiple_roots_require_action(self):
        generate="""import gdstk,sys
lib=gdstk.Library()
lib.new_cell('ONE').add(gdstk.rectangle((0,0),(1,1),layer=1))
lib.new_cell('TWO').add(gdstk.rectangle((1,1),(2,2),layer=1))
lib.write_gds(sys.argv[1])
lib['TWO'].add(gdstk.Label('external label',(1,1)))
lib.write_gds(sys.argv[2])
"""
        p=suggest_process(build_design('strip')['geometry'])
        with tempfile.TemporaryDirectory() as tmp:
            a,b=(Path(tmp)/x for x in ('two.gds','labels.gds'))
            subprocess.run([self.python,'-c',generate,str(a),str(b)],check=True)
            with self.assertRaisesRegex(ValueError,'Select one'):import_gds(a,p)
            self.assertEqual(import_gds(a,p,top_cell='TWO')['report']['top_cell'],'TWO')
            with self.assertRaisesRegex(ValueError,'TEXT'):import_gds(b,p,top_cell='TWO')

    def test_public_cli_and_http_exchange_and_input_bounds(self):
        g=build_design('strip')['geometry'];client=TestClient(app)
        response=client.post('/api/gds/stack',json={'geometry':g});self.assertEqual(response.status_code,200)
        p=response.json();self.assertEqual(client.post('/api/gds/validate',json={'process':p}).json(),p)
        out=client.post('/api/gds/export',json={'geometry':g,'process':p})
        self.assertEqual(out.status_code,200,out.text[:250])
        payload=out.json()
        saved=client.post('/api/gds/import',json={'gds_base64':payload['gds_base64'],'process':p,'sidecar':payload['sidecar']})
        self.assertEqual(saved.status_code,200);self.assertEqual(saved.json()['geometry'],g)
        for args in ({'gds_base64':base64.b64encode(b'wrong gds').decode(),'process':p},
                     {'gds_base64':payload['gds_base64'],'process':p,'path':'untrusted'}):
            self.assertEqual(client.post('/api/gds/import',json=args).status_code,422)
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);(tmp/'geometry.json').write_text(json.dumps(g))
            def cli(*args):
                return subprocess.run([sys.executable,'-m','isophotonix','gds',*args],cwd=tmp,
                            env={**os.environ,'PYTHONPATH':str(ROOT/'src')},capture_output=True,text=True)
            self.assertEqual(cli('stack','geometry.json','-o','stack.json').returncode,0)
            first=cli('export','geometry.json','--process','stack.json','-o','mask.gds','--sidecar','identity.json')
            self.assertEqual(first.returncode,0,first.stderr)
            imported=cli('import','mask.gds','--process','stack.json','--sidecar','identity.json','-o','project.json')
            self.assertEqual(imported.returncode,0,imported.stderr)
            project=normalize_project(json.loads((tmp/'project.json').read_text())).model_dump()
            self.assertEqual(project['geometry'],g);self.assertEqual(project['schema_version'],2)
            self.assertEqual(project['process'],p);self.assertIn('gds_hierarchy',project)
            self.assertNotEqual(cli('stack','geometry.json','-o','stack.json').returncode,0)
