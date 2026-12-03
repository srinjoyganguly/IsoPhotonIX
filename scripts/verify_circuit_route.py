"""Qualify physical insertion and compare its final-time field with an otherwise identical empty gap."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

# Registered before acquisition: fixed 1.55 µm Ey source, CPU, 16 cells/µm,
# 65 fs, both valid finite fields. At least one changed material cell inside the
# gap; nonzero output-lead field and relative L2 difference there > 1e-3.
# This demonstrates a physical response. It does not measure insertion loss.
LIMIT = 1e-3


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--resume-routed-job', help='Read a completed first arm from the same isolated state.')
    args=parser.parse_args()
    from backend.runtime import interpreter
    os.environ['MEEP_PYTHON']=str(interpreter('meep','cpu'))
    state=args.state.resolve()
    state.mkdir(parents=True,exist_ok=bool(args.resume_routed_job))
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    from backend.app import app
    from backend.library_layout import build_design,place_component
    from fastapi.testclient import TestClient

    p={'length_um':2.,'width_um':.5,'height_um':.22}
    left=build_design('strip',p,{'x':-4.})
    right=place_component(left['geometry'],'strip',p,{'x':4.,'y':2.},fit_domain=True)
    with TestClient(app) as client:
        def post(path,payload):
            response=client.post(path,json=payload)
            response.raise_for_status()
            return response.json()
        if args.resume_routed_job:
            import copy
            import re
            if not re.fullmatch('[0-9a-f]{32}',args.resume_routed_job):
                raise ValueError('Expected a local completed job ID.')
            recorded=client.get('/api/jobs/'+args.resume_routed_job).json()
            if recorded['status']!='completed':
                raise ValueError('Only a completed routed study can be resumed.')
            source=recorded['config']['geometry']
            if [c['family'] for c in source['components']] != ['strip','strip','s_bend']:
                raise ValueError('Saved project is not the registered fixed-strip routing case.')
            left['component']=source['components'][0]
            right['component']=source['components'][1]
            cleared=copy.deepcopy(source)
            cleared.update(components=cleared['components'][:2],objects=cleared['objects'][:2])
            cleared.pop('connections')
            right['geometry']=cleared
        route=post('/api/library/route',{'geometry':right['geometry'],'moving_component':left['component']['id'],
                 'moving_port':'out','fixed_component':right['component']['id'],'fixed_port':'in','min_radius_um':2.})
        outputs,records={},{}
        for name,geometry in (('routed',route['geometry']),('gap',right['geometry'])):
            document=post('/api/projects/validate',dict(study_type='layout-3d',geometry=geometry,
                    solver='meep',device='cpu',source_um={'x':-4.,'y':0.,'z':0.},resolution=16,
                    duration_fs=65.,wavelength_um=1.55,pml_um=.75))
            if name == 'routed' and args.resume_routed_job:
                from backend.layout_grid import rasterize
                candidate=post('/api/projects/field-1/config',document)
                if ({**candidate,'geometry':source} != recorded['config'] or
                    rasterize(candidate)[0]['epsilon_xyz_sha256'] != rasterize(recorded['config'])[0]['epsilon_xyz_sha256']):
                    raise ValueError('Requested run and saved routed job differ physically.')
                job_id=args.resume_routed_job
            else:
                job_id=post('/api/projects/field-1/jobs',document)['id']
            for _ in range(600):
                status=client.get('/api/jobs/'+job_id).json()
                if status['status']=='completed':
                    break
                if status['status'] not in ('queued','running'):
                    raise RuntimeError(status.get('error'))
                time.sleep(2)
            else:
                client.post('/api/jobs/'+job_id+'/cancel').raise_for_status()
                raise TimeoutError('Route qualification timed out.')
            folder=state/'runs'/job_id
            with np.load(folder/'arrays.npz',allow_pickle=False) as native:
                outputs[name]={key:native[key] for key in ('field','epsilon','x_um','y_um','z_um')}
            m=json.loads((folder/'metadata.json').read_bytes())
            records[name]={'job':job_id,'sha256':{f:hashlib.sha256((folder/f).read_bytes()).hexdigest()
                        for f in ('project.json','config.json','arrays.npz','metadata.json','implementation.zip')},
                       'native_worker_seconds':m['timings']['total_s'],'grid_xyz':m['grid_shape'],'time_steps':m['time_steps'],'actual_device':m['actual_device'],
                       'field_shape_zyx':list(outputs[name]['field'].shape),'versions':m['versions']}
    a,b=outputs['routed'],outputs['gap']
    if not all(np.array_equal(a[k],b[k]) for k in ('x_um','y_um','z_um')):
        raise ValueError('Control and routed samples are on different grids.')
    zz,yy,xx=np.ix_(a['z_um'],a['y_um'],a['x_um'])
    lead=(abs(zz)<=.11)&(abs(yy-2)<=.25)&(abs(xx-4)<=.5)
    ra,rb=a['field'][lead],b['field'][lead]
    change=float(np.linalg.norm(ra-rb)/max(np.linalg.norm(ra),np.linalg.norm(rb),1e-30))
    measured={'lead_samples':int(len(ra)),'output_lead_peak_routed':float(np.max(abs(ra))),
              'output_lead_peak_empty':float(np.max(abs(rb))),'relative_l2_final_time_lead_difference':change,
              'material_cells_changed':int(np.count_nonzero(a['epsilon']!=b['epsilon']))}
    passed=(all(r['actual_device']=='CPU' for r in records.values()) and
            all(np.isfinite(o['field']).all() and np.isfinite(o['epsilon']).all() for o in (a,b))
            and measured['material_cells_changed']>0 and measured['output_lead_peak_routed']>0 and change>LIMIT)
    with args.receipt.open('x') as f:
        json.dump({'schema':'isophotonix-circuit-route-field-v1','route':route['metrics'],
                'wavelength_um':1.55,'resolution':16,'duration_fs':65.,'dipole_um':[-4,0,0],
                'reference':'The same fixed access strips separated by empty cladding on the identical grid.',
                'final_time_relative_l2_threshold':LIMIT,'measured':measured,'runs':records,
                'passed':bool(passed),'scope':'Ey snapshot comparison at one time and one mesh. No modal transmission, loss or phase qualification.'},
                f,indent=2,allow_nan=False)
        f.write('\n')
    if not passed:raise SystemExit(1)
    print(json.dumps(measured))


if __name__=='__main__':
    main()
