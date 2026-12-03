"""Register new process-mask cases, perform local two-port acquisitions, and compare compact and full-wave results."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import shutil
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
PROTOCOL=ROOT/'docs/verification/fabricated-circuit-protocol.json'
PROTOCOL_SHA='c2a6699df4d099fcf1dad9f7326e1e31b5c158c1081c3ad1dde63e781075fba1'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def save(path,data):
    if path.exists():
        if load(path)!=data:raise ValueError(f'Existing evidence differs: {path}')
        return
    with path.open('x',encoding='utf-8') as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write('\n')


def load(path):
    return json.loads(path.read_bytes())


def setup(state,protocol):
    from backend.ports3d import example_ports3d
    from backend.project import normalize_project
    from backend.process_stack import suggest_process
    from isophotonix.gds import export_gds,mask_to_ports
    source=example_ports3d('straight').model_dump()
    source['geometry']['domain'].update(y=3.25,z=3.25)
    process=suggest_process(source['geometry'])
    process['layers'][0].update(layer=7,name='Finite core')
    rules={'schema':'isophotonix-mask-rules','schema_version':1,'layers':[{'layer':7,'datatype':0,'min_width_um':.6,'min_space_um':.4,'min_thickness_um':.45}]}
    save(state/'process.json',process);save(state/'rules.json',rules)
    cases={**protocol['devices'],'negative-spacing':{'length_um':8.,'gap_centers_um':[0.]}}
    for key,case in cases.items():
        folder=state/key
        folder.mkdir(exist_ok=True)
        length=case['length_um']
        centers=case['gap_centers_um']
        gap=.3 if key=='negative-spacing' else protocol['dimensions_um']['gap']
        native=example_ports3d('straight').model_dump()
        native['geometry']['name']=key
        native['geometry']['domain'].update(x=length,y=3.25,z=3.25)
        native['geometry']['objects'][0]['size']['x']=length
        if centers:
            native.update(device_kind='gap' if len(centers)==1 else 'gap_pair',gap_um=gap)
        if len(centers)==2:native['gap_center_separation_um']=centers[1]-centers[0]
        design=normalize_project(native)
        if not (folder/'design.gds').exists():
            export_gds(design.geometry,process,folder/'design.gds')
        for r in protocol['native']['meshes']:
            template=normalize_project({**source,'resolution':r}).model_dump()
            save(state/f'template-r{r}.json',template)
            if key=='negative-spacing':
                try:mask_to_ports(folder/'design.gds',process,rules,template)
                except ValueError as exc:
                    if 'Mask rules fail:' not in str(exc):raise
                    save(folder/'blocked.json',{'rejected':True,'reason':str(exc),'mask_sha256':sha(folder/'design.gds')})
                    break
                else:raise AssertionError('Sub-minimum spacing must block project creation.')
            project,proof=mask_to_ports(folder/'design.gds',process,rules,template)
            compiled=normalize_project(project).compile()
            assert proof['drc']['gds_sha256']==sha(folder/'design.gds')
            assert list(compiled.layout()[k] for k in ('port_1_x_um','port_2_x_um'))==case['ports_x_um']
            material=compiled.core
            assert compiled.geometry.domain.x==length and (material.size.y,material.size.z,material.refractive_index)==(.75,.5,2.)
            assert abs(sum(proof['gds_import']['geometry_xor_area_um2'].values()))<=1e-12
            expected_area=(length-len(centers)*gap)*.75
            assert abs(proof['drc']['layers'][0]['mask_area_um2']-expected_area)<=1e-6
            original_bounds=[[o['position']['x']-o['size']['x']/2,o['position']['x']+o['size']['x']/2] for o in design.geometry['objects']]
            assert proof['rail_bounds_um']==original_bounds
            folder_r=folder/f'r{r}';folder_r.mkdir(exist_ok=True)
            save(folder_r/'project.json',project);save(folder_r/'mask-report.json',proof)


def freeze(state):
    """Preserve a small offline worker/controller tree while other development continues."""
    target=state/'runtime-snapshot'
    manifest=state/'runtime-source.json'
    if manifest.exists():
        for name,digest in load(manifest).items():
            if sha(target/name)!=digest:raise ValueError('Frozen source changed: '+name)
        return target
    files=[*sorted((ROOT/'backend').rglob('*.py')),ROOT/'scripts/gpu_timing.py']
    hashes={}
    for source in files:
        name=source.relative_to(ROOT)
        dest=target/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as out,source.open('rb') as inp:shutil.copyfileobj(inp,out)
        hashes[str(name)]=sha(dest)
    save(manifest,hashes)
    return target


def acquire(state,protocol):
    if 'backend' in sys.modules:
        raise RuntimeError('Start acquisition in its own Python process to bind to the verified worker tree.')
    frozen=freeze(state)
    sys.path.insert(0,str(frozen))
    from backend.runtime import interpreter
    native=Path(interpreter('meep','cpu')).absolute()
    os.environ['MEEP_PYTHON']=str(native)
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    from fastapi.testclient import TestClient
    from backend.app import app, manager
    from backend.runtime import ROOT as worker_root
    assert worker_root==frozen and manager.directory.resolve()==state/'runs'
    with TestClient(app) as client:
        for r in protocol['native']['meshes']:
            for key in protocol['devices']:
                folder=state/key/f'r{r}';project=load(folder/'project.json')
                marker=folder/'submitted.json'
                if marker.exists():
                    jobid=load(marker)['job']
                else:
                    result=client.post(f"/api/projects/{project['studies'][0]['id']}/jobs",json=project)
                    if not result.is_success:raise RuntimeError((result.status_code,result.text))
                    jobid=result.json()['id']
                    save(marker,dict(job=jobid,protocol_sha256=sha(PROTOCOL),mask_sha256=sha(folder.parent/'design.gds')))
                    print(r,key,'submitted',jobid,flush=True)
                started=time.perf_counter()
                while time.perf_counter()-started<1320:
                    job=client.get('/api/jobs/'+jobid).json()
                    if job['status']=='completed':break
                    if job['status'] not in ('running','queued'):raise RuntimeError((key,r,jobid,job['status'],job.get('error')))
                    time.sleep(3)
                else:
                    client.post('/api/jobs/'+jobid+'/cancel')
                    raise TimeoutError(jobid)
                # Validate immutable project/provenance and extract the portable measured model.
                from backend.circuit_models import model_from_job
                path=manager.directory/jobid
                assert load(path/'project.json')==project
                assert load(folder/'mask-report.json')['drc']['gds_sha256']==load(marker)['mask_sha256']
                save(folder/'compact-model.json',model_from_job(path))
                print(r,key,'completed',jobid,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['prepare','acquire','analyze']);ap.add_argument('--state',type=Path,required=True)
    ap.add_argument('--receipt',type=Path)
    args=ap.parse_args();state=args.state.resolve()
    assert sha(PROTOCOL)==PROTOCOL_SHA,'Predeclared protocol changed.'
    protocol=load(PROTOCOL)
    state.mkdir(parents=True,exist_ok=True)
    if args.action=='prepare':setup(state,protocol)
    elif args.action=='acquire':acquire(state,protocol)
    else:
        from fabricated_circuit_analysis import analyze
        analyze(state,protocol,args.receipt)


if __name__=='__main__':main()
