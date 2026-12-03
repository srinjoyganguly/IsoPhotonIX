"""Acquire and verify the predeclared long finite vector-probe control used by the ellipse reader."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from qualify_fabricated_circuit import ROOT,freeze,load,save,sha

PROTOCOL=ROOT/'docs/verification/point-polarization-protocol.json'
REGISTERED='30871cf7c12edc4aad8a5ae9432779813e4dd2f153ebe39d25218fc31aa5fd3d'


def app_for(state,*,snapshot):
    if snapshot:sys.path.insert(0,str(freeze(state)))
    from backend.runtime import interpreter
    os.environ['MEEP_PYTHON']=str(Path(interpreter('meep','cpu')).absolute())
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    from backend.app import app,manager
    from fastapi.testclient import TestClient
    assert manager.directory.resolve()==state/'runs'
    return TestClient(app)


def acquire(state):
    state.mkdir(parents=True,exist_ok=True)
    with app_for(state,snapshot=True) as api:
        response=api.get('/api/materials/uniaxial-layout/example');response.raise_for_status()
        doc=response.json();doc['name']='120 fs finite crystal polarization settling control'
        doc['studies'][0]['settings'].update(resolution=16,duration_fs=120.)
        if (state/'control.json').exists():job=load(state/'control.json')['job']
        else:
            row=api.post('/api/projects/field-1/jobs',json=doc)
            if not row.is_success:raise ValueError(row.text)
            job=row.json()['id'];save(state/'control.json',{'job':job})
        print('120 fs r16 guide',job,flush=True)
        for _ in range(400):
            status=api.get('/api/jobs/'+job).json()['status']
            if status=='completed':break
            if status not in ('running','queued'):raise RuntimeError((job,status))
            time.sleep(1)
        else:raise TimeoutError(job)
        trace=api.get('/api/jobs/'+job+'/layout-probe');trace.raise_for_status()
        save(state/'trace.json',trace.json())


def independent(trace,report,plane):
    # Recover c and s using an explicit Gram system, then take real-trajectory singular axes.
    t=np.asarray(trace['times_fs']);fields=np.asarray(trace['electric'])
    lo,hi=report['requested_window_fs'];mask=(t>=lo)&(t<=hi)
    arg=2*np.pi*(t[mask]-t[mask][0])/report['period_fs']
    X=np.array([np.ones(len(arg)),np.cos(arg),np.sin(arg)])
    ids=['xyz'.index(axis) for axis in plane]
    q=np.linalg.solve(X@X.T,X@fields[mask][:,ids])[1:].T
    singular=np.linalg.svd(q,compute_uv=False)
    ratio=float(np.sign(np.linalg.det(q))*singular[1]/singular[0])
    return {'signed_minor_major_via_real_svd':ratio,'absolute_discrepancy':abs(ratio-report['ellipse']['signed_minor_major'])}


def analyze(state,original,output):
    from backend.polarization import analyze_trace
    result={'schema':'isophotonix-point-polarization-qualified-result','schema_version':1,
            'registered_protocol_sha256':sha(PROTOCOL),'runs':{}}
    jobs=[('prior_45_fs',original,load(original/'guide-r24.json')['job']),('long_120_fs',state,load(state/'control.json')['job'])]
    from backend.causal_layout import probe_response
    with app_for(state,snapshot=False) as api:
        for label,root,job in jobs:
            folder=root/'runs'/job;probe=probe_response(folder)
            stop=probe['times_fs'][-1];start=stop-5*probe['wavelength_um']/.299792458;by_plane={}
            for plane in ('xy','xz','yz'):
                opts=dict(plane=plane,start_fs=start,stop_fs=stop)
                r=analyze_trace(probe,**opts)
                if label=='long_120_fs':
                    http=api.get('/api/jobs/'+job+'/layout-probe/polarization',params=opts);http.raise_for_status()
                    if http.json()!=r:raise AssertionError('HTTP and numerical analysis differ.')
                    if plane=='xy':
                        archive=api.get('/api/jobs/'+job+'/layout-probe/polarization/export',params=opts);archive.raise_for_status()
                        dest=state/'polarization.zip'
                        if not dest.exists():
                            with dest.open('xb') as fp:fp.write(archive.content)
                if r['status']=='qualified':r['independent']=independent(probe,r,plane)
                by_plane[plane]=r
            result['runs'][label]={'job':job,'source_project_sha256':sha(folder/'project.json'),'arrays_sha256':sha(folder/'arrays.npz'),
                'native_worker_seconds':probe['metadata']['timings']['total_s'],'steps':probe['metadata']['time_steps'],
                'grid_xyz':probe['metadata']['grid_shape'],'planes':by_plane}
        full=load(state/'trace.json')
        early_stop=max(t for t in full['times_fs'] if t<=45.)
        period=full['wavelength_um']/.299792458
        result['supplemental_early_window_from_same_long_control']={plane:analyze_trace(full,plane=plane,
             start_fs=early_stop-5*period,stop_fs=early_stop) for plane in ('xy','xz','yz')}
    save(output,result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['acquire','analyze'])
    p.add_argument('--state',type=Path,required=True);p.add_argument('--original',type=Path);p.add_argument('--receipt',type=Path)
    args=p.parse_args()
    if sha(PROTOCOL)!=REGISTERED:raise ValueError('Polarization study protocol changed.')
    if args.action=='acquire':acquire(args.state.resolve())
    else:analyze(args.state.resolve(),args.original.resolve(),args.receipt.resolve())
