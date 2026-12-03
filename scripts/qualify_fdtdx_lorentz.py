"""Acquire a registered finite Lorentz E(t) through the canonical project interface, in an isolated single-CPU or reserved CUDA lane."""
import argparse
import os
from pathlib import Path
import sys
import time
from qualify_fabricated_circuit import ROOT,load,save,sha,freeze
PROTOCOL=ROOT/'docs/verification/fdtdx-lorentz-layout-protocol.json'
DIGEST='aded67b426677a2789b94526281bb2362a6e8caf7f91aa6fc5bb0071ea5f3e52'


def case_config(solver,device,mesh,duration,weak,source_control=None):
    from backend.causal_layout import example_causal_layout
    from backend.geometry_draft import evaluate_material
    c=example_causal_layout().model_dump();c.update(solver=solver,device=device,resolution=mesh,duration_fs=float(duration))
    if source_control=='common':
        c['source_um']={'x':-.75,'y':-.125,'z':0.}
    if weak:
        for mat in c['geometry']['materials']:
            for p in mat['poles']:p['delta_epsilon']=1.e-8
            n=evaluate_material(mat,mat['reference_wavelength_um'])['n']
            for o in c['geometry']['objects']:
                if o.get('material_id')==mat['id']:o['refractive_index']=n
    return c


def run(state,device,meshes,duration,solver,roles,source_control=None):
    if sha(PROTOCOL)!=DIGEST:raise ValueError('The preregistration differs from the approved acquisition.')
    if source_control is not None:
        if (sha(PROTOCOL.with_name('fdtdx-lorentz-source-location-protocol.json'))!='b1b2ccda9002e0ba495e90830a23f57a9062275ae4bb924aff9aaf983e7af685'
                or device!='cpu' or duration!=90 or not set(meshes)<={20,28}):
            raise ValueError('Choose an admitted two-mesh, 90 fs CPU source-location control.')
    elif 20 in meshes:
        raise ValueError('The 20-cell grid requires the registered source location control.')
    elif 28 in meshes or duration==120:
        if sha(PROTOCOL.with_name('fdtdx-lorentz-phase-refinement-protocol.json'))!='7159d5838e1794167efb366e60e062007c260aa7a099a2a02ccc83645ce0fada' or any((n,duration) not in ((24,120),(28,90)) for n in meshes) or device!='cpu':raise ValueError('Choose a registered additional CPU case.')
    if state.name.endswith('fixed-current') and sha(PROTOCOL.with_name('fdtdx-fixed-current-protocol.json'))!='cc2926b3a7de44e4b87f95205a273bfc8c1058e7a3f5d7005aa4650252f7a298':raise ValueError('Fixed-current registration differs.')
    state.mkdir(parents=True,exist_ok=True)
    worker=freeze(state);sys.path.insert(0,str(worker))
    from backend.solver_environment import solver_interpreter
    os.environ['FDTDX_PYTHON']=str(Path(solver_interpreter('fdtdx',device,ROOT)).absolute())
    os.environ['MEEP_PYTHON']=str(Path(solver_interpreter('meep','cpu',ROOT)).absolute())
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    from backend.app import app,manager
    from backend.project import normalize_project
    from fastapi.testclient import TestClient
    if manager.directory.resolve()!=state/'runs':raise ValueError('The native job store is not isolated.')
    with TestClient(app) as client:
        for n in meshes:
            for role in roles:
                case=f'{solver}-{device}-r{n}-{duration}fs-{role}' + ('-common-source' if source_control=='common' else '')
                cfg=case_config(solver,device,n,duration,role=='weak',source_control)
                project=normalize_project(cfg);doc=project.model_dump()
                conf=client.post('/api/projects/field-1/config',json=doc)
                if not conf.is_success or conf.json()!=cfg:raise ValueError(conf.text[:300])
                marker=state/(case+'.json')
                if marker.exists():job=load(marker)['job']
                else:
                    result=client.post('/api/projects/field-1/jobs',json=doc)
                    if not result.is_success:raise ValueError(result.text[:500])
                    job=result.json()['id'];save(marker,{'job':job,'case':case})
                print(case,job,flush=True)
                for _ in range(1800):
                    r=client.get('/api/jobs/'+job).json()
                    if r['status']=='completed':break
                    if r['status'] not in ('queued','running'):raise RuntimeError((job,r['status'],r.get('error')))
                    time.sleep(.7)
                else:raise TimeoutError(job)
                folder=state/'runs'/job;m=load(folder/'metadata.json')
                if load(folder/'project.json')!=doc or m['config']!=cfg:raise ValueError('Compiled run lost its physical project.')
                print(case,'done',m['grid_shape'],m['time_steps'],m['timings'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',required=True,type=Path)
    p.add_argument('--device',required=True,choices=['cpu','gpu']);p.add_argument('--solver',choices=['fdtdx','meep'],default='fdtdx')
    p.add_argument('--meshes',nargs='+',choices=[16,20,24,28],type=int,default=[16,24]);p.add_argument('--duration',type=int,choices=[45,90,120],default=45)
    p.add_argument('--source-control',choices=['original','common'])
    p.add_argument('--roles',nargs='+',choices=['full','weak'],default=['full','weak']);a=p.parse_args()
    if a.device=='cpu':os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    run(a.state.resolve(),a.device,a.meshes,a.duration,a.solver,a.roles,a.source_control)
