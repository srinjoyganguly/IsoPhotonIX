"""Execute a source-identical metric tooth control on the shared NVIDIA target and compare all original E/H planes."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np

from scripts.finite_metric_admission import ResourceMonitor
from scripts.measure_rectilinear_tooth import stage, powers
from scripts.qualify_rectilinear_tooth import sample, sha


def compare(directory,output,nm,wave):
    case='tooth';angle=14.5
    available=[t for t in (240,480) if (directory/f'tooth-14.5deg-{nm}nm-w{round(1000*wave)}-t{t}-cpu.json').exists()]
    if not available:
        raise ValueError('Matched independently tested CPU fields are required before the small CUDA comparison.')
    t=available[-1]
    cpu=sample(directory,case,wave,nm,t)
    if not (cpu['air_gate'] and cpu['time_gate'] and cpu['closure_gate']):
        raise ValueError('Only a temporally qualified, power-balanced periodic control can admit the matched GPU test.')
    output.mkdir(exist_ok=True,parents=True)
    new={}
    with open(os.environ.get('PHOTONICS_GPU_LOCK','/tmp/photonics-v012-gpu.lock'),'a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with ResourceMonitor() as mon:
            if mon.start['free_mib']<3072:
                raise RuntimeError('The small cell needs a clear local framebuffer for independent GPU verification.')
            for role in ('air',case):
                report,raw=stage(wave,nm,role,angle,'gpu',output,(t//2,t))
                old=directory/(raw.name.replace('-gpu.npz','-cpu.npz'))
                with np.load(old,allow_pickle=False) as a,np.load(raw,allow_pickle=False) as b:
                    for k in ('edges_x_um','edges_y_um','edges_z_um','steps','plane_indices'):
                        np.testing.assert_array_equal(a[k],b[k])
                    f=a['fields'].astype(np.complex128);g=b['fields'].astype(np.complex128)
                    reduced_axes=tuple(range(2,f.ndim))
                    norm=np.sqrt(np.sum(abs(f)**2,axis=reduced_axes))
                    diff=np.sqrt(np.sum(abs(g-f)**2,axis=reduced_axes))/norm
                new[role]={'path':raw,'original_cpu_sha256':sha(old),'gpu_sha256':sha(raw),'relative_field_l2':diff.tolist(),
                       'cuda_event_elapsed_seconds':report['performance']['cuda_event_elapsed_seconds'],'native_steps':report['native_steps'],
                       'shape':report['shape'],'dt_seconds':report['dt_seconds'],'actual_device':report['actual_device']}
    compared=powers(new['air']['path'],new['tooth']['path'])
    for r in new.values():
        del r['path']
    diff=(np.array(compared['signed_R_T'])-np.array(cpu['signed_R_T'])).tolist()
    result=dict(wavelength_um=wave,mesh_nm=nm,postpulse_um_c=t,power_difference=diff,measured_gpu=compared,fields=new,device_memory=mon.result(),
                agrees_with_same_mesh_cpu=bool(np.max(abs(np.asarray(diff)))<=.003 and max(np.max(r['relative_field_l2']) for r in new.values())<=.003))
    path=output/f'cuda-tooth-comparison-{nm}nm-{round(1000*wave)}.json'
    with path.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(result['agrees_with_same_mesh_cpu'],diff,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mesh-nm',type=int,choices=(10,20),required=True);p.add_argument('--wave',type=float,choices=(1.5,1.55,1.6),required=True)
    a=p.parse_args();compare(a.cpu_data,a.output,a.mesh_nm,a.wave)
