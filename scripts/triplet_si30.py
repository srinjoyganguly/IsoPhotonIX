"""Test a third signed line on fixed ring windows. The middle branch remains primary."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import source_si30 as s

f = s.f
p = f.p
PLAN = s.worker.PLAN.with_name('triplet-si30-protocol.json')
START = np.array([.61,.64,.67])


def basis(t,v):
    return np.c_[p.basis(t,v),np.ones(len(t))]


def lines(t,y):
    from scipy.optimize import least_squares

    norm = np.linalg.norm(y,axis=0)
    if np.any(norm==0) or not np.allclose(np.diff(t),.125,rtol=0,atol=1e-9):
        raise ValueError('Unexpected clock or dark receiver')
    y = y/norm
    a = np.diff(y,axis=0)
    h = np.lib.stride_tricks.sliding_window_view(a,len(a)//4,axis=0)
    u,sigma,_ = np.linalg.svd(h.reshape(len(h),-1),full_matrices=False)
    z = np.linalg.eigvals(np.linalg.lstsq(u[:-1,:6],u[1:,:6],rcond=None)[0])
    z = z[z.imag>0]
    pencil = np.c_[np.angle(z)/(2*np.pi),-2*np.log(abs(z))]/.125

    def residual(flat):
        b = basis(t,flat.reshape(3,2))
        return (b@np.linalg.lstsq(b,y,rcond=None)[0]-y).ravel()
    opt = least_squares(residual,np.c_[START,np.zeros(3)].ravel(),max_nfev=200,
                        ftol=1e-13,xtol=1e-13,gtol=1e-13)
    ref = opt.x.reshape(3,2)
    def order(v):
        return v[np.argsort(v[:,0])]
    return [(order(pencil),sigma[5]>=1e-13*sigma[0]),(order(ref),opt.success)]


def stage(data):
    raw = []
    primary = np.full((3,4,2,2),np.nan)
    error = np.zeros((3,2,4,3))
    errors = []
    energy = []
    for k,start in enumerate(p.prior.TIMES):
        t = np.round(data[:,0]-start,10)
        left = np.round(data[:,0],10)
        train = (t>=0)&(t<=100)
        test = ((t>100)&(t<=120)) if k<2 else ((t>=-20)&(t<0))
        cuts = [train,test,left<10,(left>=10)&(left<20)]
        if [int(c.sum()) for c in cuts]!=[801,160,80,80]:
            raise ValueError('Missing samples')
        y = data[:,1:4]
        x = t[train]-t[train].mean()
        energy.append(-(x@np.log(data[train,4]))/(x@x))
        for j,group in enumerate(f.o.GROUPS):
            for i,(v,success) in enumerate(lines(t[train],y[train][:,group])):
                ok = success and len(v)==3 and np.all(abs(v[:,0]-START)<=.01)
                row = dict(lines=v.tolist(),solver=bool(success),valid=bool(ok))
                raw.append(row)
                if not ok:
                    continue
                primary[k,j,i] = v[1]
                if j:
                    continue
                a = basis(t,v)
                c = np.linalg.lstsq(a[train],y[train],rcond=None)[0]
                d = a@c-y
                e = [np.linalg.norm(d[cut],axis=0)/np.linalg.norm(y[cut],axis=0) for cut in cuts]
                row['errors'] = np.array(e).tolist()
                error[k,i] = e
                fields = c[:6:2]-1j*c[1:6:2]
                ds = np.diff(v[:,0])
                symmetry = [np.max(abs(fields[:,1]/fields[:,0]-[-1,1,-1])),
                            np.max(abs(abs(fields[:,2]/fields[:,0])-[1,0,1])),np.ptp(ds)/ds.mean()]
                row['symmetry'] = [*symmetry,float(v[:,1].min())]
                errors.append(row['symmetry'])
    a,b = np.moveaxis(primary,-1,0)
    valid = np.isfinite(a)
    full = valid[:,0].all()
    w = error.max((0,1,3))
    h = np.array(errors)
    check = np.max(h[:,:3],0) if len(h) else np.full(3,1.)
    energy = np.array(energy)
    both = valid.all(-1)
    flags = dict(complete=valid.all(),positive=valid.any() and np.all(b[valid]>0),
        band=valid.any() and np.all(abs(a[valid]-1/1.55)<=.03),fit=full and np.all(w[:2]<=.05),
        agreement=both.any() and np.all(abs(b[both,0]/b[both,1]-1)<=.05),
        stable=valid.any() and all(np.ptp(v)<=r*v.min() for v,r in ((a[valid],.002),(b[valid],.05))),
        energy=valid.any() and np.all(energy>0) and np.all(abs((b/energy[:,None,None])[valid]-1)<=.1))
    result = dict(fail=[k for k,v in flags.items() if not v],available=int(valid.sum()),
        missing=np.flatnonzero(~valid).tolist(),available_pairs=int(both.sum()),
        min_line_rate=h[:,3].min() if len(h) else None,
        primary_range=[b[valid].min(),b[valid].max()] if valid.any() else None,
        early=bool(full and np.all(w[2:]<=.05)),errors=w.tolist() if full else None,
        symmetry=check.tolist() if full else None,adjacent=bool(full and np.all(check<=.05) and np.min(h[:,3])>0))
    return result,primary.reshape(-1,2,2),raw


def verify(flux,integrated,path):
    import scipy

    if p.sha(PLAN)!='ce28a6dd48cac530a83d6416ca8256bf743c8124df86d280b28c52bc264ddce1':
        raise ValueError('Changed plan')
    plan = json.loads(PLAN.read_bytes())
    def load(name,key):
        file = PLAN.with_name(name+'-si30.json.gz')
        if p.sha(file)!=plan[key]:
            raise ValueError('Changed receipt')
        return json.loads(gzip.decompress(file.read_bytes()))
    baseline = load('offset','offset')
    control = load('source','integrated')
    tables = list(p.inputs())
    for r in (24,32):
        row = baseline['meshes'][str(r)]
        for bus in (False,True):
            a,d = f.read(flux,r,bus)
            if d!=row['receipts'][int(bus)]:
                raise ValueError('Changed flux run')
            tables.append(a)
    for row in control['interventions']:
        a,d = s.read(integrated,row['bus'])
        if d!=row['receipt']:
            raise ValueError('Changed integrated run')
        tables.append(a)
    results,z,details = zip(*(stage(a) for a in tables))
    for a,row in zip(tables,results):
        prior = f.o.stage(a,True)[0]
        row['previous_test'] = max(x[1] for x in prior['errors'])
    z = np.array(z).reshape(5,2,12,2,2)
    mesh = [p.prior.matched(z[i:i+2]) for i in range(3)]
    aperture = []
    for i,r in enumerate((24,32),2):
        v = baseline['meshes'][str(r)]['increments']['aperture']
        y = (z[i,1]-z[i,0])[:,:,1].reshape(3,4,2)
        aperture.append(int(np.sum((y>0)&(abs(y-np.asarray(v)[:,None,None])<=.10*y))))
    passed = (all(not r['fail'] and r['early'] and (i%2 or r['adjacent']) for i,r in enumerate(results))
              and all(list(m.values())==[48]*4+[24] for m in mesh) and aperture==[24,24])
    return dict(script=p.sha(__file__),plan=p.sha(PLAN),numpy=np.__version__,scipy=scipy.__version__,
        passed=passed,
        order='16 20 24 32 integrated16, isolated then loaded. Errors train, original forecast, 0:10, 10:20. '
              'Symmetry south, east, spacing. Adjacent applies only to isolated. Aperture passes of 24 at 24 then 32. '
              'Missing indices from zero by window, all then omit N,S,E, pencil then nonlinear. Minimum signed '
              'rate over all lines of valid full-channel fits. Primary range over valid subsets.',
        details=p.save(path,details),stages=results,mesh=mesh,aperture=aperture)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('flux','integrated','output','details'):
        cli.add_argument(name,type=Path)
    a = cli.parse_args()
    p.save(a.output,verify(a.flux,a.integrated,a.details))
