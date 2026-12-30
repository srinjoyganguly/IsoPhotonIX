"""Calibrated angular probes on the isolated Cartesian r24 and r32 replicas."""
import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from scripts import flux_si30 as m

PLAN = m.PLAN.with_name('angular-si30-protocol.json')
PIN = '3bd67049142b850d6575be111a14437a0f7da540f2c7d2bfa6e6c9f94f95e1f9'
sha = m.sha
ANGLE = np.arange(128)*np.pi/64
RADIAL = np.c_[np.sin(ANGLE),np.cos(ANGLE)]
RADIAL[::32] = [[0,1],[1,0],[0,-1],[-1,0]]


def identity():
    d = m.preflight()
    if (sha(PLAN)!=PIN or
        d['worker']!='ef25241b3d85971f4acb618248bcc9b83e453aa1a713a385294bd75d3169e7ff'):
        raise ValueError('Unregistered worker')
    return dict(d,angular=sha(__file__),plan=PIN)


def reference(base,h):
    source = base/f'r{h}-isolated/samples.npy'
    if sha(source)!=json.loads(PLAN.read_bytes())['trace'][(24,32).index(h)]:
        raise ValueError('Prior trace changed')
    return np.load(source)


def sampler(sim):
    import meep as mp
    points = [(c,mp.Vector3(*(r*u))) for r in (1.125,1.25,1.375) for u in RADIAL
              for c in (mp.Ex,mp.Ey)]
    def sample():
        return m.row(sim)+[sim.get_field_point(c,p).real for c,p in points]
    return sample


def confirm(a,old):
    if a.shape!=(1603,781) or not np.isfinite(a).all():
        raise ValueError('Invalid samples')
    np.testing.assert_array_equal(a[:,0],np.arange(1603)/8)
    if a[:1283,:13].tobytes()!=old.tobytes():
        raise ValueError('Flux replay differs')
    xy = a[:,13:].reshape(len(a),3,128,2)
    np.testing.assert_array_equal(xy[:,1,[0,64,32],[1,1,0]],a[:,1:4])
    return xy


def pilot(path,d):
    path.mkdir()
    def split(s):
        read = sampler(s)
        a = []
        for i in range(32):
            s.fields.step()
            if i%2:
                a.append(read())
        return a
    s = m.build(8,False)
    for _ in range(640):
        s.fields.step()
    m.checkpoint(path/'split',s,d,[])
    a = split(s)
    s.reset_meep()
    s = m.build(8,False)
    m.restore(path/'split',s,d)
    b = split(s)
    np.save(path/'pair.npy',[a,b])
    np.testing.assert_array_equal(a,b)
    m.write(path/'pilot.json',dict(d,pair=sha(path/'pair.npy')))


def acquire(root,base,h,resume):
    start = time.monotonic()
    d = identity()
    if h==8:
        return pilot(root,d)
    if json.loads((root/'pilot.json').read_bytes())!=dict(d,pair=sha(root/'pair.npy')):
        raise ValueError('Pilot changed')
    folder = root/str(h)
    folder.mkdir(exist_ok=bool(resume))
    d.update(mesh=h,pilot=sha(root/'pilot.json'))
    old = reference(base,h)
    s = m.build(h,False)
    sample = sampler(s)
    rows = m.restore(resume,s,d) if resume else []
    while s.timestep()<720.5*h:
        s.fields.step()
        i = s.timestep()
        if i>=320*h and i%(h//4)==0:
            rows.append(sample())
        if i%(80*h)==0 and i<640*h:
            m.checkpoint(folder/str(i),s,d,rows)
    a = np.array(rows)
    p = folder/'trace.npy'
    with p.open('xb') as f:
        np.save(f,a)
    confirm(a,old)
    d.update(samples=sha(p),step=i,resume=sha(resume/'state.json') if resume else None,
             cpu=sorted(os.sched_getaffinity(0)),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             elapsed=time.monotonic()-start)
    m.write(folder/'done.json',d)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('base',type=Path)
    p.add_argument('h',type=int,choices=(8,24,32))
    p.add_argument('--resume',type=Path)
    acquire(**vars(p.parse_args()))
