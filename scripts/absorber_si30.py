"""Controlled radial boundary changes on the corrected isolated sector."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import faces_si30 as faces

m = faces.m
original_build = faces.build
PLAN = faces.PLAN.with_name('absorber-si30-protocol.json')
PIN = '43b107da02c98623ab638e0218e887179355590f2cf83a161192444eed723012'
MESH = [24,32,48]
WALLS = [(x,.75,.75) for x in (2,2.125,2.25,2.5,3,4,5)]
WALLS += [(x,h,t) for h,t in [(.75,1.5),(1.5,.75)] for x in (2,4)]


def anchor():
    old = faces.PLAN.with_name('faces-si30.json.gz')
    if (m.sha(PLAN)!=PIN or m.sha(old)!=json.loads(PLAN.read_bytes())['parent'] or
            m.sha(faces.__file__)!='763759aeffeffcf07e7db2d4bbe13d9825e296137e375b3e567a13e3acab8c84' or
            m.sha(m.__file__)!='c738dbe568c3af4736a1a06dbc536205200731d2dd4df8f3ecf0cffa0ba21c31'):
        raise ValueError('Changed baseline')
    return json.loads(gzip.decompress(old.read_bytes()))


def old_traces(path):
    if m.sha(path)!=anchor()['detail']:
        raise ValueError('Unregistered traces')
    data = json.loads(gzip.decompress(path.read_bytes()))
    return [data[f'{r}-13-cut']['data']['samples'] for r in MESH]


def build(h,j,case,wall):
    import meep as mp
    old = m.setup
    radius,z,width = wall
    size = (radius+width,2*z+1.5)
    def pulse(s):
        d = s.fields.dt
        src, = s.sources
        if (src.component!=mp.Er or src.center!=mp.Vector3(1.25) or
            not src.src.swigobj.is_integrated or s.fields.m!=j or d!=.5/h or
            s.fields.last_source_time()!=(240 if case=='cut' else 160)):
            raise ValueError('Changed field or clock')
        a = [src.src.swigobj.current((i+.5)*d,d) for i in range(int(s.fields.last_source_time()/d)+1)]
        return sha256(np.array(a).tobytes()).hexdigest()
    def setup(*args):
        nonlocal original
        s = old(*args)
        original = pulse(s)
        s.reset_meep()
        s.cell_size = mp.Vector3(size[0],0,size[1])
        s.boundary_layers = [mp.PML(width,direction=mp.R),mp.PML(.75,direction=mp.Z)]
        s.init_sim()
        return s
    original = None
    with patch.object(m,'setup',setup):
        s,check = original_build(h,j,case)
    gv = s.fields.gv
    if ((gv.nr(),gv.nz())!=(size[0]*h,size[1]*h) or pulse(s)!=original or
        [(b.direction,b.thickness) for b in s.boundary_layers]!=[(mp.R,width),(mp.Z,.75)]):
        raise ValueError('Boundary or source mismatch')
    return s,dict(check,pulse=original,grid=[gv.nr(),gv.nz()])


def checkpoint_call(func):
    # The legacy sector restart stores the native observation under 'test'.
    # Name the production pilot hash separately in both directions.
    def call(path,s,d,*args):
        info = d.copy()
        if 'test' in info:
            info['pilot'] = info.pop('test')
        return func(path,s,info,*args)
    return call


def run(root,index,r,resume):
    anchor()
    path = root/str(index)
    path.mkdir(exist_ok=True)
    wall = WALLS[index]
    info = dict(faces.identity(),wall=list(wall),absorber=m.sha(__file__),pin=PIN)
    with patch.object(faces,'identity',lambda:info.copy()),patch.object(
            faces,'build',lambda *args:build(*args,wall)),patch.object(
            m,'checkpoint',checkpoint_call(m.checkpoint)),patch.object(
            m,'restore',checkpoint_call(m.restore)):
        faces.acquire(path,r,13,'cut',resume)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('index',type=int,choices=range(len(WALLS)))
    p.add_argument('r',type=int,choices=[16,*MESH])
    p.add_argument('--resume',type=Path)
    run(**vars(p.parse_args()))
