"""Integrated Gaussian intervention on the registered small passive ring."""
import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from scripts import flux_si30 as m

PLAN = m.PLAN.with_name('source-si30-protocol.json')


def preflight():
    d = m.preflight()
    if (m.sha(PLAN)!='f38269f0d718bf8c264f7863d9a931585594e4c88370268ed9917133d9b5e09a'
            or m.sha(PLAN.with_name('offset-si30.json.gz'))!=json.loads(PLAN.read_bytes())['parent']
            or d['worker']!='ef25241b3d85971f4acb618248bcc9b83e453aa1a713a385294bd75d3169e7ff'):
        raise ValueError('Missing source registration')
    return dict(**d,control=m.sha(__file__),plan=m.sha(PLAN),integrated=True)


def pulse(integrated):
    import meep as mp
    return mp.GaussianSource(1/1.55,fwidth=.05,cutoff=4,is_integrated=integrated)


def build(r,bus):
    import meep as mp
    s = m.build(r,bus)
    s.reset_meep()
    drive = pulse(True)
    s.sources = [mp.Source(drive,component=mp.Ey,center=mp.Vector3(0,1.25))]
    s.init_sim()
    if not drive.swigobj.is_integrated or s.fields.last_source_time()!=160 or s.fields.dt!=.5/r:
        raise ValueError('Source mismatch')
    return s


def pilot(root):
    d = preflight()
    s = build(8,True)
    for _ in range(640):
        s.fields.step()
    path = root/'pilot'
    m.checkpoint(path,s,d,[])
    def block(s):
        rows = []
        for i in range(32):
            s.fields.step()
            if i%2:
                rows.append(m.row(s))
        return np.asarray(rows)
    a = block(s)
    s.reset_meep()
    s = build(8,True)
    m.restore(path,s,d)
    b = block(s)
    np.savez(path/'pilot.npz',unbroken=a,resumed=b)
    np.testing.assert_array_equal(a,b)
    m.write(path/'verified.json',dict(d,split=m.sha(path/'pilot.npz')))


def acquire(root,bus,resume):
    d = preflight()
    p = root/'pilot'
    if json.loads((p/'verified.json').read_bytes())!=dict(d,split=m.sha(p/'pilot.npz')):
        raise ValueError('Missing pilot')
    start = time.perf_counter()
    d.update(r=16,bus=bus)
    s = build(16,bus)
    folder = root/('loaded' if bus else 'isolated')
    folder.mkdir(exist_ok=bool(resume))
    rows = m.restore(resume,s,d) if resume else []
    while s.meep_time()<320.25:
        s.fields.step()
        i = s.timestep()
        if i%4==0 and i>=5120:
            rows.append(m.row(s))
        if i in (2560,5120,7680):
            m.checkpoint(folder/str(i),s,d,rows)
    a = np.asarray(rows)
    if a.shape!=(1283,13) or not np.array_equal(a[:,0],np.arange(1283)/8) or not np.all(a[:,4]>0):
        raise ValueError('Incomplete observations')
    raw = folder/'samples.npy'
    with raw.open('xb') as stream:
        np.save(stream,a,allow_pickle=False)
    d.update(samples=m.sha(raw),pilot=m.sha(p/'verified.json'),steps=s.timestep(),
             resume=m.sha(resume/'state.json') if resume else None,cpu=sorted(os.sched_getaffinity(0)),
             elapsed=time.perf_counter()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    m.write(folder/'run.json',d)
    print(d,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--bus',action='store_true')
    parser.add_argument('--resume',type=Path)
    args = parser.parse_args()
    if args.pilot:
        args.root.mkdir()
        pilot(args.root)
    else:
        acquire(args.root,args.bus,args.resume)
