"""Restartable single-harmonic isolated ring. One pinned CPU and hidden GPU."""
import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from scripts import integrated_si30 as src

sha = src.m.sha
write = src.m.write
PLAN = src.PLAN.with_name('sector-si30-protocol.json')
CASES = ('base','r3','r4','z','cut','dt','axis')


def identity():
    d = src.preflight()
    if sha(PLAN) != '85fe7bd2dacbff582d7c6a95e808c51c9319cffd7bdcd4847fca7f169e938e15':
        raise ValueError('Changed registration')
    return dict(d, sector=sha(PLAN), run=sha(__file__))


def setup(mesh, order, case):
    import meep as mp
    v = mp.Vector3
    radius = {'r3':3, 'r4':4}.get(case, 2)
    height = 1.5 if case=='z' else .75
    c = .0625 if case in ('dt','axis') else .5
    cutoff = 6 if case=='cut' else 4
    drive = mp.GaussianSource(1/1.55,fwidth=.05,cutoff=cutoff,is_integrated=True)
    s = mp.Simulation(dimensions=mp.CYLINDRICAL, m=order, resolution=mesh, Courant=c,
        accurate_fields_near_cylorigin=case=='axis', cell_size=v(radius+.75,0,2*height+1.5),
        boundary_layers=[mp.PML(.75,direction=d) for d in (mp.R,mp.Z)],
        default_material=mp.Medium(index=1.44), geometry=[mp.Block(center=v(1.25),
            size=v(.5,mp.inf,.25), material=mp.Medium(index=3.48))],
        sources=[mp.Source(drive,component=mp.Er,center=v(1.25))])
    s.init_sim()
    if s.fields.last_source_time()!=40*cutoff or s.fields.dt!=c/mesh or not drive.swigobj.is_integrated:
        raise ValueError('Unexpected source clock')
    pts = [v(.875),v(1.125),v(1.25),v(1.375),v(1.625),v(1.25,0,.25)]
    np.testing.assert_allclose([s.get_epsilon_point(x) for x in pts], np.square([1.44]+[3.48]*3+[1.44]*2))
    return s


def sample(s):
    import meep as mp
    v = mp.Vector3
    a, b = 1.875, .625
    t = s.meep_time()-s.fields.last_source_time()
    e = np.array([s.get_field_point(mp.Er,v(r)) for r in (1.125,1.25,1.375)])
    s.fields.synchronize_magnetic_fields()
    try:
        u = s.field_energy_in_box(center=v(a/2),size=v(a,0,2*b))
        f = s.flux_in_box(mp.R,center=v(a),size=v(0,0,2*b))
        z = [sign*s.flux_in_box(mp.Z,center=v(a/2,0,sign*b),size=v(a)) for sign in (-1,1)]
    finally:
        s.fields.restore_magnetic_fields()
    row = [t,*e.real,u,f,*z,*e.imag]
    if not np.isfinite(row).all() or u<=0:
        raise ArithmeticError('Invalid observation')
    return row


def checkpoint(path,s,d,rows):
    path.mkdir()
    s.dump_fields(str(path/'state.h5'))
    np.save(path/'trace.npy',rows,allow_pickle=False)
    write(path/'record.json',dict(d,step=s.timestep(),test=sample(s),
          files={name:sha(path/name) for name in ('state.h5','trace.npy')}))
    print(path,s.meep_time(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)


def restore(path,s,d):
    rec = json.loads((path/'record.json').read_bytes())
    if any(rec[k]!=v for k,v in d.items()) or any(sha(path/k)!=v for k,v in rec['files'].items()):
        raise ValueError('Stale restart')
    s.load_fields(str(path/'state.h5'))
    if sample(s)!=rec['test'] or s.timestep()!=rec['step']:
        raise ArithmeticError('Inexact checkpoint')
    return np.load(path/'trace.npy',allow_pickle=False).tolist()


def acquire(root,mesh,order,case,resume=None):
    start = time.monotonic()
    d = identity()
    pilot = root/'pilot'
    if mesh!=16:
        if json.loads((pilot/'ok.json').read_bytes())!=dict(d,test=sha(pilot/'split.npy')):
            raise ValueError('Restart not checked')
    elif (order,case,resume)!=(11,'base',None):
        raise ValueError('Only use r16 for restart')
    folder = pilot if mesh==16 else root/f'{mesh}-{order}-{case}'
    folder.mkdir(exist_ok=bool(resume))
    s = setup(mesh,order,case)
    tick = int(round(.125/s.fields.dt))
    if mesh==16:
        for _ in range(640*tick):
            s.fields.step()
        path = pilot/'restart'
        checkpoint(path,s,d,[])
        def sequence(s):
            rows = []
            for i in range(32*tick):
                s.fields.step()
                if (i+1)%tick==0:
                    rows.append(sample(s))
            return np.array(rows)
        first = sequence(s)
        s.reset_meep()
        s = setup(mesh,order,case)
        restore(path,s,d)
        pair = np.stack([first,sequence(s)])
        np.save(pilot/'split.npy',pair)
        np.testing.assert_array_equal(*pair)
        write(pilot/'ok.json',dict(d,test=sha(pilot/'split.npy')))
        return
    d.update(mesh=mesh,order=order,case=case,test=sha(pilot/'ok.json'))
    rows = restore(resume,s,d) if resume else []
    first = int(8*s.fields.last_source_time())*tick
    while s.timestep()<first+1602*tick:
        s.fields.step()
        i = s.timestep()
        if i>=first and i%tick==0:
            rows.append(sample(s))
        if i%(800*tick)==0:
            checkpoint(folder/str(i),s,d,rows)
    data = np.asarray(rows)
    np.testing.assert_array_equal(data[:,0],np.arange(1603)/8)
    with (folder/'samples.npy').open('xb') as stream:
        np.save(stream,data,allow_pickle=False)
    d.update(samples=sha(folder/'samples.npy'),step=i,cpu=sorted(os.sched_getaffinity(0)),
        resume=sha(resume/'record.json') if resume else None,elapsed=time.monotonic()-start,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(folder/'done.json',d)
    print(d,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('mesh',type=int,choices=(16,24,32,48))
    p.add_argument('order',type=int,choices=range(10,17))
    p.add_argument('--case',choices=CASES,default='base')
    p.add_argument('--resume',type=Path)
    acquire(**vars(p.parse_args()))
