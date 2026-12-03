"""Audit the preregistered source-driven grating search against native full-wave fields and exact binomial statistics."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from qualify_periodic import compare
from periodic_receipt import check_periodic_receiver, VECTOR_RECEIVER
from backend.design_objectives import analyze
from backend.periodic_results import measured_arrays
from backend.sweep_results import result

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_bytes())


class RecordedJobs:
    """Read the immutable case files without opening a service or acquiring a worker."""
    def __init__(self, directory):
        from threading import RLock
        self.lock=RLock()
        self.directory=directory
        self.jobs={j['id']:j for j in (read(f) for f in directory.glob('*/job.json'))}


def stage(store,ticket):
    return analyze(result(store,ticket['request_id'],order=-1))


def basis(store,ticket):
    view=stage(store,ticket)
    out={}
    for r in view['rows']:
        h=int(r['coordinates'][0]);directory=store.directory/r['job_id']
        cfg=read(directory/'config.json');meta,arr=measured_arrays(directory,cfg)
        idx=np.flatnonzero(arr['orders']==-1).item()
        out[h]=dict(job=r['job_id'],spectrum=arr['power_t'][:,idx].tolist(),worst_band_power=r['score'],
                    config_sha256=r['config_sha256'],actual_device=meta['actual_device'],native_wall_s=meta['total_seconds'])
    assert set(out)=={31,63}
    return out


def measure(directory,main):
    training=RecordedJobs(main);local=RecordedJobs(directory/'studio/runs')
    coarse=stage(training,read(directory/'coarse-ticket.json'))
    refined=stage(training,read(directory/'refined-ticket.json'))
    uniform=stage(local,read(directory/'uniform-ticket.json'))
    spec=read(ROOT/'docs/verification/design-tolerance-protocol.json')
    reference=basis(training,read(directory/'original-basis-ticket.json'))
    optimum=basis(training,read(directory/'selected-basis-ticket.json'))
    sample=basis(local,read(directory/'sample-basis-ticket.json'))
    winner=refined['best_measured']
    input_data=read(directory/'selected-native-input.json')
    assert input_data['selected_job']==winner['job_id'] and input_data['cases'][0]['layers'][0]['width_um']==winner['coordinates'][0]
    assert input_data['cases'][0]['layers'][1]['width_um']==winner['coordinates'][1]
    expected_hash=hashlib.sha256((directory/'selected-native-input.json').read_bytes()).hexdigest()
    folder=training.directory/optimum[63]['job']
    cfg=read(folder/'config.json');_,data=measured_arrays(folder,cfg)
    spectra=[]
    for j in range(len(cfg['wavelength_um'])):
        row={}
        for k in ('r','t'):
            row[k+'_real']=data[k][j].real;row[k+'_imag']=data[k][j].imag;row['order_'+k.upper()]=data['power_'+k][j]
        spectra.append(row)
    native=[]
    for file in sorted(directory.glob('native-*/*.json')):
        n=read(file)
        record=input_data['cases'][0]
        mesh=int(file.stem.rsplit('nx',1)[1])
        if mesh not in (128,256,384):
            raise ValueError('Unregistered mesh in selected-design study.')
        check_periodic_receiver(n,expected_hash,case=record['id'],wavelength_um=cfg['wavelength_um'],period_um=record['period_um'],
            thickness_um=sum(l['thickness_um'] for l in record['layers']),top_index=record['top_index'],polarization='TM',
            mesh=mesh,windows=([320,80],[640,160]),implementation=VECTOR_RECEIVER)
        differences=compare((data['orders'],spectra),n,.01)
        max_power=max(v['maximum_order_power_error'] for v in differences.values())
        phase=max(v['maximum_eligible_phase_error_rad'] for v in differences.values() if v['maximum_eligible_phase_error_rad'] is not None)
        drift=max(max(s['dft_drift']) for s in n['stages'].values())
        closure=float(max(abs(np.array(n['flux_R'])+np.array(n['flux_T'])-1)))
        native.append(dict(mesh=n['cells_per_period'],window=n['settling_windows_um_c'],sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            version=n['meep_version'],device=n['device'],wall_s=n['total_wall_s'],stages=n['stages'],physical_planes=n['physical_planes_um'],
            power_error=max_power,phase_error_rad=phase,flux_closure=closure,maximum_receiver_drift=drift,
            comparisons=differences,checks={'power':max_power<=.015,'phase':phase<=.08,'flux':closure<=.005,'settlement':drift<=.0001}))
    native.sort(key=lambda r:(r['mesh'],r['window']))
    def pair(v):return max(abs(np.asarray(v[31]['spectrum'])-v[63]['spectrum']))
    delta=optimum[63]['worst_band_power']-reference[63]['worst_band_power']
    first=uniform['rows'][0]
    sensitive=abs(sample[63]['worst_band_power']-uniform['threshold']) <= abs(sample[63]['worst_band_power']-first['score'])
    hashes=[c['config_sha256'] for c in uniform['rows']]
    declared_seed=int(re.search(r'seed (\d+)',spec['tolerance']['generator']).group(1))
    assert uniform['count']==spec['tolerance']['draws'] and uniform['sampling']['seed']==declared_seed
    assert len(set(hashes))==len(hashes)
    if uniform['passed']==uniform['count']:
        expected_lower=.025**(1/uniform['count'])
        assert np.allclose(uniform['process_uncertainty']['confidence_interval'],[expected_lower,1.],atol=1e-14,rtol=0)
    return {'schema':'isophotonix-measured-design-tolerance-v1','protocol_sha256':hashlib.sha256((ROOT/'docs/verification/design-tolerance-protocol.json').read_bytes()).hexdigest(),
            'coarse':coarse,'refined':refined,'original_basis':reference,'selected_basis':optimum,
            'maximum_target_order_basis_difference':{'original':float(pair(reference)),'selected':float(pair(optimum))},
            'worst_band_power_improvement_at_63':delta,'basis_gate':bool(max(pair(reference),pair(optimum))<=.002),
            'improvement_confirmed':delta>0,'tolerance_trials':uniform,'first_draw_refinement':sample,
            'first_draw_near_classification_margin':bool(sensitive),'independent_interval':read(directory/'statistical-reference.json'),
            'independent_native_input':input_data,'native':native,
            'original_registered_native_checked':any(v['mesh']==256 and v['window']==[640,160] for v in native),
            'refinement_protocol_sha256':hashlib.sha256((ROOT/'docs/verification/design-tolerance-refinement-protocol.json').read_bytes()).hexdigest(),
            'finest_registered_native_checked':any(v['mesh']==384 and v['window']==[640,160] for v in native),
            'finest_available_native_passed':all(native[-1]['checks'].values()) if native else False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('training_runs',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();m=measure(a.directory,a.training_runs)
    a.output.write_text(json.dumps(m,indent=2,allow_nan=False)+'\n')
    print(m['selected_basis'][63]['spectrum'],m['worst_band_power_improvement_at_63'],[(r['mesh'],r['window'],r['checks']) for r in m['native']])
