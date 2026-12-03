"""Bound the next rectilinear finite-grating GPU acquisition using measured native peak and CUDA XLA memory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'docs/verification/finite-fiber-rectilinear-device-protocol.json'
MIB=2**20

def protocol(geometry,terminal=None):
    if terminal is not None:
        from scripts.metric_terminal_control import PROTOCOL as terminal_protocol, STUDIES
        if terminal not in STUDIES or geometry not in ('compact','tidy3d'):
            raise ValueError('Unregistered terminal geometry or study.')
        return terminal_protocol
    if geometry in ('ansys-compact','lumerical'):
        return ROOT/'docs/verification/finite-fiber-ansys-metric-protocol.json'
    if geometry in ('compact','tidy3d'):
        return PROTOCOL
    raise ValueError('Unknown physical metric-grating benchmark.')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def free_gpu():
    exe=shutil.which('nvidia-smi') or '/usr/lib/wsl/lib/nvidia-smi'
    lines=subprocess.check_output([exe,'--query-gpu=name,memory.total,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    if len(lines)!=1:
        raise ValueError('One local NVIDIA device is required for a hardware-specific admission.')
    name,total,used,free=lines[0].rsplit(',',3)
    return dict(name=name.strip(),total_mib=int(total),used_mib=int(used),free_mib=int(free))


class ResourceMonitor:
    def __init__(self):
        self.start=free_gpu()
        self.stop=threading.Event()
        self.samples=[self.start]
        self.thread=threading.Thread(target=self._observe,daemon=True)
    def _observe(self):
        while not self.stop.wait(.15):
            self.samples.append(free_gpu())
    def __enter__(self):
        self.thread.start()
        return self
    def __exit__(self,*_):
        self.stop.set();self.thread.join()
        self.samples.append(free_gpu())
    def result(self):
        if any(s['name']!=self.start['name'] or s['total_mib']!=self.start['total_mib'] for s in self.samples):
            raise ValueError('Device identity changed during a native measurement.')
        return dict(initial=self.start,global_peak_mib=max(s['used_mib'] for s in self.samples),samples=len(self.samples))


def project(base,actual,telemetry,candidate):
    for v in (base,actual,candidate):
        if v['protocol_sha256']!=sha(protocol(v['geometry'],v.get('terminal_control'))) or v['protocol_sha256']!=candidate['protocol_sha256'] or v['fdtdx_version']!='0.6.3' or v['domain']!='mirror-y' or v['requested_target']!='gpu':
            raise ValueError('The profile uses a different physical protocol, solver, domain or target.')
        if v['role']!=candidate['role'] or v['worker_sha256']!=candidate['worker_sha256'] or v['grid_implementation_sha256']!=candidate['grid_implementation_sha256'] or v.get('observation_implementation_sha256')!=candidate.get('observation_implementation_sha256'):
            raise ValueError('Require the same native propagation operator, mesh code and role.')
    if any(v.get(key)!=candidate.get(key) for v in (actual,base) for key in ('curved_geometry_sha256','fiber_implementation_sha256','terminal_control','terminal_implementation_sha256','base_grating_protocol_sha256')):
        raise ValueError('The physical curved silicon or fiber operator differs.')
    if candidate['geometry'] in ('tidy3d','lumerical') and candidate['local_tooth_nm']<40 and base['geometry']!=candidate['geometry']:
        raise ValueError('Fine finite-grating admission needs a measured full twenty-tooth baseline.')
    if base['executed_steps'] or candidate['executed_steps'] or actual['executed_steps']!=1:
        raise ValueError('Memory qualification needs two abstract CUDA executables and one actual native step.')
    if any(plan['setup_backend']!='cpu' or plan['actual_execution_device'] is not None for plan in (base,candidate)):
        raise ValueError('The shape-only candidate must have zero native electromagnetic evolution and host allocation.')
    if actual['setup_backend']!='gpu' or actual['performance']['platform']!='gpu' or actual['actual_execution_device'] is None:
        raise ValueError('Reference requires a measured GPU step.')
    if any(base[k]!=actual[k] for k in ('geometry','half_y_shape','local_tooth_nm','source_eh_sha256')):
        raise ValueError('Native baseline shape, geometry or physical source differs from its abstract executable.')
    if base['cuda_device_kind']!=candidate['cuda_device_kind'] or actual['device_kind']!=candidate['cuda_device_kind'] or telemetry['initial']['name']!=actual['device_kind']:
        raise ValueError('Profile must use one identified GPU.')
    cpu=float(base['xla_compiled_live_bytes'])/MIB
    observed=float(actual['xla_compiled_live_bytes'])/MIB
    next_mem=float(candidate['xla_compiled_live_bytes'])/MIB
    if min(cpu,observed,next_mem)<=0 or abs(cpu-observed)>.05*observed:
        raise ValueError('The abstract baseline must predict actual executable memory to five percent.')
    count=int(np.prod(candidate['half_y_shape']))
    old_count=int(np.prod(base['half_y_shape']))
    ratio=max(1.,count/old_count)
    native=max(observed,telemetry['global_peak_mib']-telemetry['initial']['used_mib'])
    estimate=max(native*max(ratio,next_mem/cpu), next_mem+ratio*max(0.,native-cpu))
    return dict(geometry=candidate['geometry'],mesh_nm=candidate['local_tooth_nm'],role=candidate['role'],
                device_kind=candidate['cuda_device_kind'],native_cells=count,baseline_cells=old_count,cell_ratio=ratio,
                actual_baseline_peak_mib=native,baseline_xla_mib=observed,candidate_xla_mib=next_mem,
                estimated_runtime_mib=estimate,required_free_mib=1.2*estimate+1024)


def qualify(base_path,step_path,telemetry_path,candidate_path):
    read=lambda p:json.loads(p.read_bytes())
    trace=read(telemetry_path)
    if trace['native_report_sha256']!=sha(step_path):
        raise ValueError('GPU peak telemetry belongs to another acquisition.')
    values=project(read(base_path),read(step_path),trace['telemetry'],read(candidate_path))
    current=free_gpu()
    return dict(schema='isophotonix-native-rectilinear-admission-v1',protocol_sha256=sha(protocol(values['geometry'],read(candidate_path).get('terminal_control'))),
                profile=values,at_profile=current,fits_at_profile=values['required_free_mib']<=current['free_mib'],
                evidence={key:{'file':p.name,'sha256':sha(p)} for key,p in
                          [('baseline',base_path),('observed',step_path),('telemetry',telemetry_path),('candidate',candidate_path)]})


def accept(path,nm,role,geometry='tidy3d',terminal=None):
    if path is None:
        raise ValueError('A measured hardware-specific admission file is required.')
    a=json.loads(path.read_bytes())
    evidence={}
    for k,p in a['evidence'].items():
        f=path.parent/p['file']
        if f.parent!=path.parent or sha(f)!=p['sha256']:
            raise ValueError('Missing or changed native admission evidence.')
        evidence[k]=f
    fixed=qualify(evidence['baseline'],evidence['observed'],evidence['telemetry'],evidence['candidate'])
    if a['profile']!=fixed['profile'] or a['protocol_sha256']!=sha(protocol(geometry,terminal)):
        raise ValueError('Admission no longer reconstructs from the native measurements.')
    native=json.loads(evidence['candidate'].read_bytes())
    if native.get('terminal_control')!=terminal:
        raise ValueError('Memory admission belongs to a different terminal control.')
    if terminal is not None and (native.get('terminal_implementation_sha256')!=sha(Path(__file__).with_name('metric_terminal_control.py')) or native.get('base_grating_protocol_sha256')!=sha(PROTOCOL)):
        raise ValueError('Memory controls require the measured geometry and base protocol.')
    if (native['worker_sha256']!=sha(Path(__file__).with_name('measure_finite_metric.py')) or
            native['grid_implementation_sha256']!=sha(Path(__file__).with_name('finite_grating_metric_grid.py')) or
            native.get('observation_implementation_sha256')!=sha(Path(__file__).with_name('metric_observation_plane.py'))):
        raise ValueError('Memory must be measured with the current worker, mesh, and physical observation plane.')
    if geometry in ('ansys-compact','lumerical') and (native.get('curved_geometry_sha256')!=sha(Path(__file__).with_name('metric_focusing_grating.py')) or
            native.get('fiber_implementation_sha256')!=sha(Path(__file__).with_name('metric_focusing_setup.py'))):
        raise ValueError('The curved fiber or chip grid differs from its measured memory baseline.')
    p=fixed['profile']
    if (p['geometry'],p['mesh_nm'],p['role'])!=(geometry,nm,role):
        raise ValueError('Physical geometry, stage role and resolution must match the admitted one.')
    if not fixed['fits_at_profile'] or fixed['at_profile']['name']!=p['device_kind']:
        raise ValueError(f"Native stage needs {p['required_free_mib']:.1f} MiB, available {fixed['at_profile']['free_mib']} MiB.")
    return fixed


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('baseline','observed','telemetry','candidate','output'):
        p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args();r=qualify(a.baseline,a.observed,a.telemetry,a.candidate)
    with a.output.open('x') as fp:
        json.dump(r,fp,indent=2,allow_nan=False);fp.write('\n')
    print(r['profile'],r['fits_at_profile'])
