"""Physical fixed-terminal routing, including exact obstacle admission and round trips."""
import copy
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from fastapi.testclient import TestClient

from backend.app import app
from backend.geometry_draft import validate_geometry
from backend.library_layout import build_design, connect_ports, connection_status, place_component
from backend.reproduce import geometry_bundle
from backend.routing import route_ports


def fixture(dy=2., angle=0., height=.22, material='generic-core', width=.5):
    rad=math.radians(angle)
    def pose(x,y):
        return {'x':x*math.cos(rad)-y*math.sin(rad),'y':x*math.sin(rad)+y*math.cos(rad),
                'rotation_deg':angle}
    p={'length_um':2.,'width_um':.5,'height_um':.22}
    first=build_design('strip',p,pose(-4.,0.))
    both=place_component(first['geometry'],'strip',{**p,'height_um':height,'width_um':width},
                         pose(4.,dy),material,fit_domain=True)
    g=both['geometry']
    g['domain']={'x':30.,'y':30.,'z':4.}
    return dict(geometry=g,moving_component=first['component']['id'],moving_port='out',
                fixed_component=both['component']['id'],fixed_port='in',min_radius_um=2.)


def obstacle(g,kind='box',x=0.,y=1.,z=0.,sx=.3,sy=.3,h=.22,**extra):
    item=copy.deepcopy(g['objects'][0])
    item.pop('component_id')
    item.update(id='obstacle',name='Obstacle',kind=kind,visible=False,
                position={'x':x,'y':y,'z':z},size={'x':sx,'y':sy,'z':h},**extra)
    g['objects'].append(item)
    return item


class RouteTests(unittest.TestCase):
    def test_signed_rotated_geometry_length_radius_and_preservation(self):
        for dy,angle in ((2.,0.),(-2.,0.),(2.,90.),(-2.,-45.),(0.,180.)):
            with self.subTest(offset=dy,angle=angle):
                args=fixture(dy,angle)
                before=copy.deepcopy(args['geometry'])
                record=route_ports(**args); g=record['geometry']; m=record['metrics']
                self.assertEqual(args['geometry'],before)
                self.assertEqual(g['objects'][:-1],before['objects'])
                self.assertEqual(g['components'][:-1],before['components'])
                self.assertEqual(len(g['objects']),3)
                self.assertEqual(len({e['id'] for e in record['connections']}),2)
                self.assertEqual([v['state'] for v in connection_status(g)],['aligned','aligned'])
                self.assertEqual(validate_geometry(json.loads(json.dumps(g))),g)
                self.assertAlmostEqual(m['signed_offset_um'],dy)
                self.assertEqual(m['family'],'s_bend' if dy else 'strip')
                # Independent length bound using a dense polygonal chain on the analytic curve.
                y=lambda j:dy*(1-math.cos(math.pi*j/10000))/2
                estimate=sum(math.hypot(6/10000,y(i)-y(i-1)) for i in range(1,10001))
                self.assertAlmostEqual(m['length_um'],estimate,places=7)
                if dy:self.assertAlmostEqual(m['min_radius_um'],2*36/(math.pi**2*abs(dy)))
                else:self.assertIsNone(m['min_radius_um'])

    def test_preexisting_pending_link_replaced_once_and_occupied_port_refused(self):
        args=fixture()
        before=connect_ports(**{k:v for k,v in args.items() if k!='min_radius_um'})
        args['geometry']=before['geometry']
        result=route_ports(**args)
        self.assertNotIn(before['connection']['id'],[e['id'] for e in result['connections']])
        self.assertEqual(len(result['geometry']['connections']),2)
        args['geometry']=result['geometry']
        with self.assertRaisesRegex(ValueError,'already'):route_ports(**args)

    def test_radius_material_height_noncoplanar_nonfacing_and_spoofed_terminal_refused(self):
        for args,reason in ((fixture(height=.3),'height'),(fixture(width=.7),'width'),
                            (fixture(material='silicon-reference'),'material'),({**fixture(),'min_radius_um':4},'radius')):
            with self.subTest(reason=reason),self.assertRaisesRegex(ValueError,reason):route_ports(**args)
        for edit,reason in ((lambda p:p.update(z=.05),'plane'),(lambda p:p.update(angle_deg=90),'opposing'),
                            (lambda p:p.update(x=2.8),'face')):
            args=fixture();port=args['geometry']['components'][1]['ports'][0];edit(port)
            with self.assertRaisesRegex(ValueError,reason):route_ports(**args)
        for v in (0.,float('nan'),True):
            with self.assertRaises(ValueError):route_ports(**{**fixture(),'min_radius_um':v})

    def test_obstacles_rotated_hidden_touching_contained_and_overpass(self):
        for kwargs in ({'rotation_deg':45.},{'sx':.01,'sy':.01},{'sx':10.,'sy':8.},
                       {'kind':'cylinder','radius':.03},{'kind':'ring','radius':.9,'inner_radius':.8}):
            args=fixture();obstacle(args['geometry'],**kwargs)
            with self.subTest(kwargs=kwargs),self.assertRaisesRegex(ValueError,'Obstacle'):route_ports(**args)
        # The circle's bounding box reaches a strip corner, but its disk does not.
        args=fixture(0.)
        obstacle(args['geometry'],'cylinder',x=3.20,y=.45,radius=.22)
        self.assertEqual(route_ports(**args)['metrics']['family'],'strip')
        for z,should_block in ((.22,False),(.219,True)):
            args=fixture();obstacle(args['geometry'],z=z)
            if should_block:
                with self.assertRaisesRegex(ValueError,'Obstacle'):route_ports(**args)
            else:self.assertEqual(len(route_ports(**args)['connections']),2)
        # In-plane material contact along the strip edge is a conflict.
        args=fixture(0.);obstacle(args['geometry'],y=.4,sy=.3)
        with self.assertRaisesRegex(ValueError,'Obstacle'):route_ports(**args)

    def test_polygon_and_annulus_holes_do_not_block_clear_route(self):
        def square(r):
            return [{'x':x,'y':y} for x,y in ((-r,-r),(r,-r),(r,r),(-r,r))]
        for kw in ({'kind':'polygon','vertices':square(8),'holes':[square(7)],'rotation_deg':21.},
                   {'kind':'ring','radius':8.,'inner_radius':7.}):
            args=fixture();obstacle(args['geometry'],y=0.,**kw)
            self.assertEqual(len(route_ports(**args)['connections']),2)

    def test_exact_candidate_sdk_api_and_standalone_export(self):
        from isophotonix.routing import route_ports as sdk_route
        args=fixture(-2.)
        self.assertEqual(sdk_route(**args)['metrics'],route_ports(**args)['metrics'])
        client=TestClient(app)
        route=client.post('/api/library/route',json=args)
        self.assertEqual(route.status_code,200)
        self.assertEqual(client.post('/api/library/route',json={**args,'fit_domain':True}).status_code,422)
        g=route.json()['geometry']
        with tempfile.TemporaryDirectory() as scratch:
            directory=Path(scratch)
            with zipfile.ZipFile(io.BytesIO(geometry_bundle(g))) as archive:archive.extractall(directory)
            (directory/'request.json').write_text(json.dumps(args))
            verify=("import json; from workbench_runtime import route_ports,connection_status; "
                    "r=route_ports(**json.load(open('request.json'))); "
                    "assert len(r['geometry']['objects'])==3; assert all(e['state']=='aligned' for e in connection_status(r['geometry']))")
            subprocess.run([sys.executable,'-c',verify],cwd=directory,check=True,capture_output=True)
