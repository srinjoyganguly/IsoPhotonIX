"""Reconstruct common-current phasors and the TIR termination checks from saved native runs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from analyze_fdtdx_lorentz import late


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def stage(folder):
    meta=read(folder/'metadata.json')
    with np.load(folder/'arrays.npz',allow_pickle=False) as f:
        t,ey=f['probe_times_fs'],f['probe_electric'][:,1]
        fit=late(t,ey,1.55,90)
        digest=hashlib.sha256(t.tobytes()+ey.tobytes()).hexdigest()
    source=meta['source']['position_um'];probe=meta['field_probe']['position_um']
    request=meta['config']
    source_ok=list(source.values())==[-.75,-.125,0.]
    probe_ok=list(probe.values())==[.75,.15,0.]
    fit.update(grid=meta['grid_shape'],time_steps=meta['time_steps'],wall_s=meta['timings']['total_s'],
               source_and_probe_matched=source_ok and probe_ok,trace_sha256=digest,
               native_arrays_sha256=sha(folder/'arrays.npz'))
    return fit,request


def phase(root,old):
    result={}
    for kind in ('original','half-open','pml'):
        result[kind]={}
        for r in (20,28):
            if kind=='pml' and r==28:
                rejected=[read(root/kind/f'{s}-r28-{role}.admission.json') for s in ('meep','fdtdx') for role in ('full','weak')]
                if any(x['admitted'] for x in rejected):raise ValueError('Missing unchanged admission limit.')
                result[kind][str(r)]={'admitted':False,'reason':rejected[0]['reason']}
                continue
            stages={};ratios={};valid=True
            for s in ('meep','fdtdx'):
                amplitudes=[]
                for role in ('full','weak'):
                    marker=old/f'{s}-cpu-r{r}-90fs-{role}-common-source.json'
                    baseline=old/'runs'/read(marker)['job']
                    folder=baseline if kind=='original' else root/kind/f'{s}-r{r}-{role}'
                    fit,request=stage(folder)
                    if kind=='half-open':
                        prior=read(baseline/'metadata.json')['config']
                        prior=dict(prior,interface_sampling=prior.get('interface_sampling','cell-center'))
                        if request|{'interface_sampling':prior['interface_sampling']}!=prior:
                            raise ValueError('Physical setup or excitation changed alongside the interface.')
                    valid=valid and fit['qualified'] and fit['source_and_probe_matched']
                    stages[s+'-'+role]=fit
                    amplitudes.append(complex(*fit['phasor_re_im'][-1]))
                ratios[s]=amplitudes[0]/amplitudes[1]
            phase=float(np.angle(ratios['fdtdx']/ratios['meep']))
            magnitude=abs(abs(ratios['fdtdx'])-abs(ratios['meep']))
            result[kind][str(r)]=dict(stages=stages,ratios_re_im={k:[v.real,v.imag] for k,v in ratios.items()},
                                     FDTDX_minus_Meep_phase_rad=phase,magnitude_difference=magnitude,
                                     passed=bool(valid and abs(phase)<=.18 and magnitude<=.15))
    for r in ('20','28'):
        for role in ('full','weak'):
            k='fdtdx-'+role
            if result['half-open'][r]['stages'][k]['trace_sha256']!=result['original'][r]['stages'][k]['trace_sha256']:
                raise ValueError('Unchanged FDTDX trajectory failed independent bitwise check.')
    return dict(schema='isophotonix-common-current-yee-validation-v1',protocol='mode-material-controls-protocol.json',
                controls=result,coefficient_audit=read(root/'yee/audit.json'),thresholds=dict(phase_rad=.18,amplitude=.15),
                identical_FDTDX_CPU_traces_after_assignment=True)


def tir(root):
    rows=[];profiles=[]
    for axis in ('forward','mirrored'):
        folder=root/'tir'/axis
        assessment=read(folder/'assessment.json')
        for c in assessment['controls']:
            key={k:c[k] for k in ['case','resolution_cells_per_um','max_complex_window_change','gates','qualified']}
            last=c['windows'][-1]
            key.update(orientation=axis,late={k:last[k] for k in ['R','T','r','t','EH_R','EH_T','energy_error',
                       'max_complex_error_continuum','max_complex_error_FDFD128']})
            rows.append(key)
        for r in (40,80):
            for kind in ('reference','TIR','tunnelling'):
                stage=folder/f'{kind}-{r}';m=read(stage/'metadata.json')
                if m['sha256']!=sha(stage/'arrays.npz'):raise ValueError('TIR fields checksum mismatch.')
                profiles.append(dict(orientation=axis,case=kind,resolution=r,arrays_sha256=m['sha256'],
                                scalar_bulk=m['bulk_gate'],operator_samples=m['owned_ez_bulk_samples'],
                                operator_max_inverse_epsilon_error=m['max_owned_ez_inverse_epsilon_error'],
                                maximum_scalar_error=m['maximum_bulk_epsilon_error'],actual_cpu_wall_s=m['cpu_wall_s']))
    return dict(schema='isophotonix-tir-native-ez-termination-v1',protocol='mode-material-controls-protocol.json',
                rows=rows,profiles=profiles)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--historical',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    for name,doc in [('fixed-current-yee-interface',phase(a.root,a.historical)),('native-tir-material-termination',tir(a.root))]:
        (a.output/(name+'.json')).write_text(json.dumps(doc,separators=(',',':'),allow_nan=False)+'\n')
