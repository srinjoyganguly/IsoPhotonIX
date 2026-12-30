"""Discrete face control at the same annulus and identical cylindrical source."""
import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from scripts import review_sector_si30 as ref

m = ref.m
PLAN = m.PLAN.with_name("faces-si30-protocol.json")
LO, HI = 1.44**2, 3.48**2


def identity():
    d = m.identity()
    p = json.loads(PLAN.read_bytes())
    file = m.PLAN.with_name('sector-si30-clock.json')
    if m.sha(file)!='ab2af22f9e6633e55b64302eb47448480a610c4773dd365bfff9951b19613388':
        raise ValueError('Different clock correction')
    if (m.sha(PLAN)!='70cc508e9862a0fe52f05575936adf6e53b05ae70ffa10201e5e855131aaa050' or
        m.sha(ref.__file__)!=json.loads(file.read_bytes())['after'] or m.sha(m.PLAN.with_name('sector-si30-id.json'))!=p['baseline']):
        raise ValueError('Different baseline')
    return dict(d,faces=m.sha(__file__),intervention=m.sha(PLAN))


def eps(r,z,h):
    def fraction(delta):
        return min(1,max(0,.5+h*delta))
    return LO+(HI-LO)*fraction(.25-abs(r-1.25))*fraction(.125-abs(z))


def audit(s,h):
    import meep as mp
    # Er, Ephi and Ez have half offsets (1,0), (0,0), (0,1) in (r,z).
    indices = (mp.R,mp.P,mp.Z)
    values = []
    for comp,d,i0,j0 in ((mp.Er,mp.R,1,0),(mp.Ep,mp.P,0,0),(mp.Ez,mp.Z,0,1)):
        for i in range(-h//2-2+i0,h//2+3,2):
            for j in range(-h//4-2+j0,h//4+3,2):
                site = mp.veccyl(1.25+i/(2*h),j/(2*h))
                # In half-grid integers, each coordinate contributes 0, 1/2 or 1.
                fill = np.clip([1+h//2-abs(i),1+h//4-abs(j)],0,2).prod()/4
                a = [s.fields.get_chi1inv(comp,q,site) for q in indices]
                b = [float(d==q)/(LO*(1-fill)+HI*fill) for q in indices]
                values.append(np.max(np.abs(np.subtract(a,b))))
    return len(values),float(max(values))


def faces(s,cart=False):
    import meep as mp
    c,d = ((mp.Ex,mp.Ey,mp.Ez),(mp.X,mp.Y,mp.Z)) if cart else (
          (mp.Er,mp.Ep,mp.Ez),(mp.R,mp.P,mp.Z))
    pts = [(1.25,z,2) for z in (-.125,.125)]
    if not cart:
        pts.extend([(r,0.,0) for r in (1.,1.5)])
    rows = []
    for r,z,n in pts:
        site = mp.vec(r,0.,z) if cart else mp.veccyl(r,z)
        observed = [s.fields.get_chi1inv(x,y,site).real for x,y in zip(c,d,strict=True)]
        target = [2/(LO+HI)]*3
        target[n] = (.5/LO+.5/HI)
        rows.append([observed,target])
    return np.array(rows)


def build(h,j,case):
    import meep as mp
    s = m.setup(h,j,case)
    end,dt = s.fields.last_source_time(),s.fields.dt
    def waveform():
        src, = s.sources
        assert src.component==mp.Er and src.src.swigobj.is_integrated
        return [src.src.swigobj.current((i+.5)*dt,dt) for i in range(int(end/dt)+1)]
    w = waveform()
    original = faces(s)
    s.reset_meep()
    s.epsilon_func = lambda p: eps(p.x,p.z,h)
    s.geometry = []
    s.eps_averaging = False
    s.init_sim()
    if dt!=s.fields.dt or end!=s.fields.last_source_time() or w!=waveform():
        raise ValueError('Source changed')
    corrected = faces(s)
    count,err = audit(s,h)
    np.testing.assert_allclose(*corrected.swapaxes(0,1),rtol=0,atol=1e-10)
    if err>1e-10:
        raise ValueError(f'Native tensor error {err}')
    return s,dict(original=original.tolist(),applied=corrected.tolist(),count=count,error=err)


def pilot(root):
    path = root/'pilot'
    path.mkdir()
    d = identity()
    for h in (24,32):
        s = m.src.m.build(h,False)
        a = faces(s,True)
        np.save(path/f'cart{h}.npy',a)
        np.testing.assert_allclose(*a.swapaxes(0,1),rtol=0,atol=1e-10)
        s.reset_meep()
    for h in (24,32,48):
        s,check = build(h,13,'base')
        m.write(path/f'{h}.json',check)
        s.reset_meep()
    def split(s):
        x = []
        for i in range(128):
            s.fields.step()
            if i%4==3:
                x.append(m.sample(s))
        return x
    s,_ = build(16,11,'base')
    for _ in range(2560):
        s.fields.step()
    m.checkpoint(path/'restart',s,d,[])
    a = split(s)
    s.reset_meep()
    s,_ = build(16,11,'base')
    m.restore(path/'restart',s,d)
    b = split(s)
    np.save(path/'split.npy',[a,b])
    np.testing.assert_array_equal(a,b)
    m.write(path/'ok.json',dict(d,test=m.sha(path/'split.npy')))


def acquire(root,r,j,case,resume):
    start = time.monotonic()
    if r==16:
        return pilot(root)
    d = identity()
    p = root/'pilot'
    if json.loads((p/'ok.json').read_bytes())!=dict(d,test=m.sha(p/'split.npy')):
        raise ValueError('Missing preflight')
    folder = root/f'{r}-{j}-{case}'
    folder.mkdir(exist_ok=bool(resume))
    s,check = build(r,j,case)
    d.update(mesh=r,order=j,case=case,test=m.sha(p/'ok.json'),material=check)
    rows = m.restore(resume,s,d) if resume else []
    first = int(s.fields.last_source_time()*2*r)
    while s.timestep()<first+1602*(r//4):
        s.fields.step()
        i = s.timestep()
        if i>=first and i%(r//4)==0:
            rows.append(m.sample(s))
        if i%(300*r)==0:
            m.checkpoint(folder/str(i),s,d,rows)
    a = np.array(rows)
    np.testing.assert_array_equal(a[:,0],np.arange(1603)/8)
    with (folder/'samples.npy').open('xb') as f:
        np.save(f,a)
    d.update(samples=m.sha(folder/'samples.npy'),step=i,cpu=sorted(os.sched_getaffinity(0)),
             resume=m.sha(resume/'record.json') if resume else None,
             peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed=time.monotonic()-start)
    m.write(folder/'done.json',d)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('r',type=int,choices=(16,24,32,48))
    p.add_argument('j',type=int,choices=range(10,17))
    p.add_argument('--case',choices=['base','cut'],default='base')
    p.add_argument('--resume',type=Path)
    acquire(**vars(p.parse_args()))
