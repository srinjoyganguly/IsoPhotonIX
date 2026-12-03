"""Run one by-name target through the installed local API, checking placement, timing and saved fields."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import ZipFile
import numpy as np


def request(url,payload=None,*,raw=False):
    data=None if payload is None else json.dumps(payload).encode()
    with urlopen(Request(url,data=data,headers={'Content-Type':'application/json'}),timeout=45) as response:
        return response.read() if raw else json.load(response)


def acquire(origin,folder,target,comparison):
    if urlparse(origin).hostname not in ('127.0.0.1','localhost','::1'):
        raise ValueError('Expected the installed local application.')
    probe=request(origin+'/api/beamz/planar/target?device='+target)
    if not probe['available']:raise RuntimeError(probe)
    project=request(origin+'/api/beamz/planar/example')
    project['id']=uuid4().hex;project['name']='Registered BeamZ '+target.upper()+' guided propagation'
    study=project['studies'][0];study['settings']['device']=target
    base=origin+'/api/projects/'+study['id']
    cfg=request(base+'/config',project)
    new=request(base+'/jobs',project);job=new['id'];print('Admitted '+job,flush=True)
    start=time.monotonic();job_url=origin+'/api/jobs/'+job
    while time.monotonic()-start<160:
        status=request(job_url)
        if status['status']=='completed':break
        if status['status'] not in ('running','queued'):raise RuntimeError(status)
        time.sleep(1)
    else:raise TimeoutError('Native target job did not complete in 160 s.')
    data=request(job_url+'/beamz-planar?frame=2');request(job_url+'/passport')
    bundle=request(job_url+'/reproduce',raw=True);pkg=folder/(target+'-api.zip');pkg.write_bytes(bundle)
    (folder/(target+'-observed.json')).write_text(json.dumps({'rows':data['rows'],'probe_frame':data['frame_index'],'name':data['metadata']['device_name']}))
    return check_saved(folder,target,comparison,job,data)


def check_saved(folder,target,comparison,job,data):
    bundle=(folder/(target+'-api.zip')).read_bytes()
    with ZipFile(io.BytesIO(bundle)) as z:
        cfg=json.loads(z.read('config.json'))
        raw=z.read('reference/arrays.npz')
        with np.load(io.BytesIO(raw),allow_pickle=False) as f, np.load(comparison,allow_pickle=False) as baseline:
            checks={};gates={}
            for name in ('wavelength_um','valid_bin','reflection_phase_valid','transmission_phase_valid','device_x_um','device_y_um','device_epsilon','reference_epsilon','device_frame_times_fs','device_window_fs'):
                gates[name+'_exact']=bool(np.array_equal(f[name],baseline[name]))
            for name in ('transmission','reflection'):
                x,y=f[name],baseline[name]
                difference=float(np.max(abs(x-y)))
                eligible=f[name+'_phase_valid'] & baseline[name+'_phase_valid']
                phase=float(np.max(abs(np.angle(x[eligible]/y[eligible])),initial=0))
                checks[name+'_max_complex_abs']=difference
                checks[name+'_max_phase_rad']=phase
                gates[name+'_complex']=difference<=.002
                gates[name+'_phase']=phase<=.01
            x,y=f['device_frames'].astype(float),baseline['device_frames'].astype(float)
            norm=np.linalg.norm(y.reshape((len(y),-1)),axis=1)
            strong=norm>1e-6*max(norm)
            difference=x-y;peak=float(np.max(abs(y)))
            relative=np.linalg.norm(difference[strong].reshape((strong.sum(),-1)),axis=1)/norm[strong]
            checks['time_fs']=f['device_frame_times_fs'].tolist()
            checks['strong_frame_indices']=np.flatnonzero(strong).tolist()
            checks['cpu_frame_l2_over_peak']= (norm/max(norm)).tolist()
            checks['strong_frame_relative_l2']=relative.tolist()
            checks['all_frames_maximum_absolute_error_over_global_cpu_peak']=(np.max(abs(difference),axis=(1,2))/peak).tolist()
            checks['weak_frame_absolute_error_over_peak']=float(np.max(abs(difference[~strong]),initial=0)/peak)
            gates['strong_frames_relative_l2']=bool(np.all(relative<=.002))
            gates['weak_frames_absolute_error']=checks['weak_frame_absolute_error_over_peak']<=1e-5
        metadata=json.loads(z.read('reference/metadata.json'))
    assert metadata['config']==cfg and metadata['device']==target and all(row['valid'] for row in data['rows'])
    for stage in metadata['timings'].values():
        assert stage['actual_platform']==target
        p=stage['performance']
        assert p['platform']==target and p['synchronized_step_seconds']>0 and p['step_batches']==2
        if target=='gpu':assert 'NVIDIA' in p['device_kind'].upper() and p['cuda_event_elapsed_seconds']>0
    result={'schema':'isophotonix-beamz-planar-cross-target-v1','target':target,'job_id':job,'device_name':metadata['device_name'],
            'versions':metadata['versions'],'precision':metadata['precision'],'timings':metadata['timings'],'checks_against_cpu':checks,'gates':gates,'all_cross_target_gates_passed':all(gates.values()),
            'source_config_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            'cpu_arrays_sha256':hashlib.sha256(comparison.read_bytes()).hexdigest(),'native_arrays_sha256':hashlib.sha256(raw).hexdigest(),
            'portable_bundle_sha256':hashlib.sha256(bundle).hexdigest(),'spectrum':data['rows']}
    (folder/(target+'-qualification.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+chr(10));print(result['checks_against_cpu'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--origin',required=True);p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','gpu'],required=True);p.add_argument('--cpu-arrays',type=Path,required=True)
    p.add_argument('--analyze-downloaded',metavar='JOB_ID',help='reuse the downloaded bundle and observed API spectrum without another solver run')
    args=p.parse_args()
    if args.analyze_downloaded:
        check_saved(args.folder,args.device,args.cpu_arrays,args.analyze_downloaded,json.loads((args.folder/(args.device+'-observed.json')).read_bytes()))
    else:
        acquire(args.origin,args.folder,args.device,args.cpu_arrays)
