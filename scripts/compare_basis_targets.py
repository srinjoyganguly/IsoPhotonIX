"""Compare the registered native CPU and NVIDIA diffraction sequences at identical physical inputs."""
import argparse
import json
from pathlib import Path
import numpy as np


def compare(state,cpu,gpu):
    records=[]
    for a,b in zip(cpu['controls']['multiorder']['acquisitions'],gpu['controls']['multiorder']['acquisitions'],strict=True):
        paths=[state/'runs'/row['job_id'] for row in (a,b)]
        configs=[json.loads((p/'config.json').read_bytes()) for p in paths]
        platforms=[cfg.pop('device') for cfg in configs]
        if platforms!=['cpu','gpu'] or configs[0]!=configs[1]:
            raise ValueError('CPU/GPU comparison requires identical physical inputs and different actual targets.')
        with np.load(paths[0]/'arrays.npz') as left,np.load(paths[1]/'arrays.npz') as right:
            matches=all(np.array_equal(left[k],right[k]) for k in ('orders','wavelength_um','valid_bin'))
            if not matches or not left['valid_bin'].all():raise ValueError('Native order coordinates or validity masks disagree.')
            power=max(float(np.max(abs(left[k]-right[k]))) for k in ('power_r','power_t'))
            phase=[];complex_error=[]
            for name in ('r','t'):
                valid=(left['power_'+name]>.01)&(right['power_'+name]>.01)
                phase.extend(abs(np.angle(left[name][valid]*right[name][valid].conj())).tolist())
                complex_error.append(float(np.max(abs(left[name]-right[name]))))
            angle=max(phase,default=None)
        meta=json.loads((paths[1]/'metadata.json').read_bytes())
        if 'NVIDIA' not in meta['actual_device'].upper() or meta['timings']['cuda_event_elapsed_seconds'] is None:
            raise ValueError('Missing native NVIDIA identity or CUDA event measurement.')
        records.append({'half_orders':a['half_orders'],'masks_match':matches,'max_abs_order_power_difference':power,
            'max_phase_difference_rad':angle,'max_abs_complex_difference_all_orders':max(complex_error),'eligible_phases':len(phase),
            'cuda_seconds':meta['timings']['cuda_event_elapsed_seconds'],'gpu':meta['actual_device'],
            'within_registered_limits':angle is not None and angle<=1e-8 and power<=1e-9})
    return {'schema':'isophotonix-basis-target-equivalence-v1','protocol_sha256':gpu['protocol_sha256'],'levels':records,
            'all_pass':bool(records) and all(r['within_registered_limits'] for r in records)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for s in ('state','cpu','gpu','output'):parser.add_argument('--'+s,type=Path,required=True)
    a=parser.parse_args();result=compare(a.state,json.loads(a.cpu.read_bytes()),json.loads(a.gpu.read_bytes()))
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['all_pass'],[(r['half_orders'],r['max_abs_order_power_difference'],r['cuda_seconds']) for r in result['levels']])
