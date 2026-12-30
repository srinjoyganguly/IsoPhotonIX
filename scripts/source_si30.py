"""Quantify the longitudinal field of the truncated dipole without calibrating to a ring."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np

from scripts import integrated_si30 as worker
from scripts import review_flux_si30 as f


EPS = 3.48**2
OMEGA = 2*math.pi/1.55
P0 = (1j*cmath.exp(-8+80j*OMEGA)/OMEGA).real


def projection(size):
    """Projection on the longitudinal Fourier axis and symmetric y-edge weights."""
    x = np.sin(np.pi*np.arange(size)/size)**2
    xz = x[:,None]+x
    return (1.+sum(np.sum((1-s)*s/(xz+s)) for s in x[1:]))/size**3


def longitudinal(d):
    """Real-space periodic Poisson solve on the actual staggered native fields."""
    side = d.shape[1:]
    count = np.prod(side)
    matrix = np.eye(count).reshape((count,*side))
    lap = np.zeros_like(matrix)
    div = 0.
    for i,v in enumerate(d):
        lap += 2*matrix-np.roll(matrix,1,axis=i+1)-np.roll(matrix,-1,axis=i+1)
        div += v-np.roll(v,1,axis=i)
    # Fix the gauge with a projector onto constant potential. Restore
    # the uniform displacement separately because it has no divergence.
    phi = np.linalg.solve(lap.reshape(count,count)+1/count,div.ravel()).reshape(side)
    return np.array([phi-np.roll(phi,-1,axis=i)+v.mean() for i,v in enumerate(d)])


def homogeneous(r,integrated,first=None):
    import meep as mp

    s = mp.Simulation(cell_size=mp.Vector3(8/r,8/r,8/r),resolution=r,Courant=.5,
        default_material=mp.Medium(index=3.48),k_point=mp.Vector3(),
        sources=[mp.Source(worker.pulse(integrated),component=mp.Ey,center=mp.Vector3())])
    s.init_sim()
    if s.fields.dt!=.5/r or s.fields.last_source_time()!=160:
        raise ValueError('Clock mismatch')
    s.fields.step()
    if first is not None:
        first.append(s.get_field_point(mp.Dy,mp.Vector3()).real)
    for _ in range(320*r):
        s.fields.step()
    d = np.empty((3,8,8,8))
    for axis,key in enumerate((mp.Dx,mp.Dy,mp.Dz)):
        for cell in np.ndindex(8,8,8):
            position = (np.asarray(cell)-4+np.eye(3)[axis]/2)/r
            d[axis][cell] = s.get_field_point(key,mp.Vector3(*position)).real
    direct = s.get_field_point(mp.Dy,mp.Vector3()).real
    np.testing.assert_allclose(d[1,4,3:5,4].mean(),direct,rtol=0,atol=1e-11)
    s.reset_meep()
    return float(longitudinal(d)[1,4,3:5,4].mean()/EPS)


def current(r):
    src = worker.pulse(False).swigobj
    dt = .5/r
    i = range(320*r+1)
    sample = [src.current(k*dt,dt).real for k in i]
    # Retain the direct accumulation. Diagnose cancellation and the difference
    # between (k+1)*dt and k*dt+dt using a common-clock telescoping sum.
    repeated = -sum(sample)*dt
    accurate = -math.fsum(sample)*dt
    shared = math.fsum(src.dipole(k*dt).real-src.dipole((k+1)*dt).real for k in i)
    rel = [v/P0-1 for v in (src.dipole(0.).real,repeated,accurate,shared)]
    return dict(r=r,relative_errors=rel,passed=max(map(abs,rel[:2]))<=1e-9)


def controls():
    d = worker.preflight()
    fine = projection(192)
    err = abs(projection(96)/fine-1)
    currents = [current(r) for r in (16,20,24,32)]
    periodic = []
    for r in (16,32):
        expected = projection(8)*P0*r**3/EPS
        a,b = [homogeneous(r,j) for j in (False,True)]
        errors = [a/expected-1,b/expected]
        periodic.append(dict(r=r,expected=expected,raw=a,integrated=b,relative_errors=errors,
                             passed=bool(max(map(abs,errors))<=1e-8)))
    return dict(meta=d,P0=P0,projected=fine,relative_grid_change=err,currents=currents,
                periodic=periodic,passed=bool(err<=1e-5 and all(c['passed'] for c in currents+periodic)))


def read(root,bus):
    path = root/('loaded' if bus else 'isolated')
    raw = path/'samples.npy'
    reg = path/'run.json'
    rec = json.loads(reg.read_bytes())
    meta = worker.preflight()
    pilot = root/'pilot'
    check = pilot/'verified.json'
    if json.loads(check.read_bytes())!=dict(meta,split=f.m.sha(pilot/'pilot.npz')):
        raise ValueError('Unexpected split control')
    with np.load(pilot/'pilot.npz',allow_pickle=False) as pair:
        np.testing.assert_array_equal(pair['unbroken'],pair['resumed'])
    meta.update(samples=f.m.sha(raw),r=16,bus=bus,steps=10248,pilot=f.m.sha(check))
    a = np.load(raw,allow_pickle=False)
    if (any(rec[k]!=v for k,v in meta.items()) or len(rec['cpu'])!=1 or
            a.shape!=(1283,13) or not np.array_equal(a[:,0],np.arange(1283)/8) or
            not np.isfinite(a).all() or np.any(a[:,4]<=0)):
        raise ValueError('Unexpected intervention')
    return a,f.m.sha(reg)


def estimate(a):
    s,branch,rows = f.o.stage(a,True)
    offsets = np.array([[c['offset'] for c in row['checks']] for row in rows])
    return dict(north_range=[offsets[:,:,0].min(),offsets[:,:,0].max()],
                means=offsets.mean((0,1)).tolist(),failures=s['fail']),branch


def verify(flux,integrated):
    report = controls()
    report['script'] = f.m.sha(__file__)
    report['analysis'] = f.m.sha(f.o.__file__)
    cases = []
    interventions = []
    tables = list(f.p.inputs())
    for r in (16,20,24,32):
        prediction = report['projected']*P0*r**3/EPS
        for bus in (False,True):
            a = tables.pop(0) if r<24 else f.read(flux,r,bus)[0]
            fit,old = estimate(a)
            error = fit['means'][0]/prediction-1
            cases.append(dict(r=r,bus=bus,**fit,predicted=prediction,relative_error=error,
                              passed=bool(abs(error)<=(.10 if r<24 else .05))))
            if r==16:
                b,digest = read(integrated,bus)
                new,branches = estimate(b)
                change = abs(branches/old-1)
                counts = np.sum(change<=[.002,.05],axis=(0,1))
                effect = abs(new['means'][0]/fit['means'][0])
                energy = [f.integrate(b,t) for t in f.p.prior.TIMES]
                raw,_,_ = f.o.stage(b,False)
                interventions.append(dict(**new,bus=bus,receipt=digest,residual_ratio=effect,
                    uncorrected_failures=raw['fail'],energy_windows=[v['passed'] for v in energy],
                    maximum_errors=np.max([v['errors'] for v in energy],axis=0).tolist(),
                    primary_passes=counts.tolist(),max_change=np.nanmax(change,axis=(0,1)).tolist(),
                    passed=bool(effect<=.1 and np.all(counts==24))))
    report.update(forecast=cases,interventions=interventions,
        order='Receiver means north, south, east. Current errors dipole, direct sum, compensated sum, common clock. '
              'Primary comparisons frequency then rate out of 24. Flux errors closure, log rate, symmetry, decimation.',
        controls_passed=report['passed'],passed=report['passed'] and all(c['passed'] for c in cases+interventions))
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('flux','integrated','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    data = verify(args.flux,args.integrated)
    f.p.save(args.output,data)
    print('Complete prediction with all controls',data['passed'])
