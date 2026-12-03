"""Check the finite-gap CUDA result directly from the editor solids and native E/H phasors."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def geometry_check(project, config, eps):
    """Evaluate the two axis-aligned physical boxes at the finite-volume centers."""
    axes = 'xyz'
    domain = project['geometry']['domain']
    coords = {a: ((np.arange(n)+.5)/n-.5)*domain[a]
              for a, n in zip(axes, reversed(eps.shape))}
    expected = np.full_like(eps, config['cladding_index']**2)
    boxes = project['geometry']['objects']
    if len(boxes) != 2 or any(o['kind'] != 'box' or o['rotation_deg'] != 0 for o in boxes):
        raise ValueError('Expected the registered two-box gap.')
    for box in boxes:
        ix = [np.flatnonzero(abs(coords[a]-box['position'][a]) < box['size'][a]/2)
              for a in reversed(axes)]
        expected[np.ix_(*ix)] = box['refractive_index']**2
    in_core = expected != config['cladding_index']**2
    return {'shape_zyx':list(eps.shape), 'mismatched_voxels':int(np.count_nonzero(expected != eps)),
            'core_voxels':int(np.count_nonzero(in_core)),
            'gap_cells_on_axis':int(np.count_nonzero(~in_core[eps.shape[0]//2, eps.shape[1]//2]))}


def project_modal(phasors, mode_e, mode_h, dx):
    """Transverse Lorentz overlap via vector cross products, integrated on each aperture."""
    field = np.moveaxis(phasors[:, :, 0], 1, -1).astype(complex)
    e, h = (np.moveaxis(a, 1, -1) for a in (mode_e, mode_h))
    def integral(first, second):
        return np.sum(np.cross(first, second)[..., 0], axis=(1, 2))*dx**2
    norm = .5*integral(e, h.conj()).real
    if np.any(norm <= 0):
        raise ValueError('A selected +x mode has nonpositive real power.')
    a = integral(field[..., :3], h.conj())
    b = integral(e.conj(), field[..., 3:])
    return np.column_stack((a+b, a-b))/(4*np.sqrt(norm)[:, None])


def reconstruct(job, dx):
    projected = {}
    discrepancy = []
    with np.load(job/'port-modes.npz',allow_pickle=False) as modes:
        for direction in ('forward','reverse'):
            for physical in ('device','reference'):
                with np.load(job/f'{physical}-{direction}-monitors.npz',allow_pickle=False) as monitors:
                    if not np.array_equal(monitors['frequency_per_um'],modes['frequency_per_um']):
                        raise ValueError('Native modal and field frequency axes differ.')
                    for side in ('left','right'):
                        amplitudes = project_modal(monitors[side+'_phasors'],modes['mode_e'],modes['mode_h'],dx)
                        discrepancy.append(float(np.max(abs(amplitudes-monitors[side+'_amplitudes']))))
                        projected[physical,direction,side] = amplitudes
        order = np.argsort(1/modes['frequency_per_um'])
    matrix = np.empty((len(order),2,2),dtype=complex)
    for col, (direction,side,other) in enumerate((('forward','left','right'),('reverse','right','left'))):
        incident = projected['reference',direction,side][:,col]
        reflected = (projected['device',direction,side]-projected['reference',direction,side])[:,1-col]
        matrix[:,col,col] = reflected/incident
        matrix[:,1-col,col] = projected['device',direction,other][:,col]/incident
    return matrix[order], max(discrepancy)


def secondary(primary, reference, protocol):
    thresholds = protocol['cross_solver_gates']
    power_gate = thresholds['modal_power_abs_max']
    phase_gate = thresholds['direct_measured_phase_rad_max_where_both_channel_powers_exceed_0.01']
    cfg,gcfg = read(reference/'config.json'),read(primary/'config.json')
    if {**cfg, 'solver':gcfg['solver'],'device':gcfg['device']} != gcfg:
        raise ValueError('Cross-solver physical configuration mismatch.')
    with np.load(primary/'sparameters.npz') as gpu,np.load(reference/'sparameters.npz') as meep:
        a,b=gpu['s'],meep['s']
        if not np.all(abs(gpu['wavelength_um']-meep['wavelength_um']) <= 4*np.spacing(gpu['wavelength_um'])):
            raise ValueError('Wavelength grid mismatch.')
        valid=(gpu['valid_bin'] & gpu['mode_valid'] & meep['valid_bin'] & meep['mode_valid'])
        powers=abs(a)**2-abs(b)**2
        phases=np.angle(a*b.conj())
        power_mask=np.broadcast_to(valid[:,None,None],a.shape)
        phase_mask=power_mask & (abs(a)**2 > .01) & (abs(b)**2 > .01)
        channels={}
        for i in range(2):
            for j in range(2):
                ok=phase_mask[:,i,j]
                channels[f'S{i+1}{j+1}']={
                    'power_delta_gpu_minus_meep':np.round(powers[:,i,j],10).tolist(),
                    'phase_gpu_minus_meep_rad':[float(x) if v else None for x,v in zip(phases[:,i,j],ok)],
                    'phase_pass':[bool(abs(x)<=phase_gate) if v else None for x,v in zip(phases[:,i,j],ok)]}
        return {'meep_job':reference.name,'joint_valid_bins':valid.tolist(),'channels':channels,
                'powers_tested':int(power_mask.sum()),'powers_passed':int(np.sum(power_mask & (abs(powers)<=power_gate))),
                'phases_tested':int(phase_mask.sum()),'phases_passed':int(np.sum(phase_mask & (abs(phases)<=phase_gate)))}


def audit(state, protocol_path, current_meep, historical_meep):
    protocol=read(protocol_path)
    cfg=read(state/'acquisition.json')
    job=state/'runs'/cfg['job']
    with np.load(job/'arrays.npz',allow_pickle=False) as fields:
        geo=geometry_check(read(job/'project.json'),read(job/'config.json'),fields['raw_epsilon'])
    matrix,amplitude_diff=reconstruct(job,1/read(job/'config.json')['resolution'])
    with np.load(job/'sparameters.npz',allow_pickle=False) as native:
        max_s=float(abs(matrix-native['s']).max())
        largest=np.linalg.svd(matrix,compute_uv=False)[:,0]
        wave=native['wavelength_um'].tolist()
    records=[('api',job)]
    for kind in ('python','notebook'):
        replay=read(state/(kind+'-replay.json'))
        records.append((kind,state/replay['result_path']))
    stages={}
    identities=[]
    for execution,path in records:
        meta=read(path/'metadata.json')
        entries={}
        for name,s in meta['settlement'].items():
            p=s['performance']
            if not s['settled'] or p['device']!='cuda:0' or p['cuda_event_elapsed_seconds']<=0:
                raise ValueError('A native measurement or explicit GPU attribution is missing.')
            identities.append(p['acquisition_id'])
            entries[name]={'acquisition_id':p['acquisition_id'],'steps':p['steps'],
                           'cuda_event_s':p['cuda_event_elapsed_seconds'],'synchronized_s':p['synchronized_step_seconds'],
                           'compile_s':p['compile_seconds']}
        stages[execution]={'worker_wall_s':meta['total_seconds'],'stages':entries}
    physical=protocol['measurement_gates']
    if geo['mismatched_voxels'] or max_s>1e-10 or len(set(identities))!=12:
        raise ValueError('Geometry, independent raw-field projection, or acquisition identity failed.')
    return {'schema':1,'job':job.name,'wavelength_um':wave,'physical_geometry':geo,
            'max_abs_reprojected_modal_amplitude_difference':amplitude_diff,'max_abs_reconstructed_s_difference':max_s,
            'largest_modal_singular_value':largest.tolist(),'passivity_gate':bool(np.all(largest<=physical['fundamental_2x2_largest_singular_value_max'])),
            'timing':stages,'timing_scope':'CUDA events bracket native stepping batches. They exclude mode solves, compilation, I/O and serialized setup. Exclusive kernel-active time was not measured.',
            'historical_meep':secondary(job,historical_meep,protocol),
            'current_meep':secondary(job,current_meep,protocol),'convention_evidence':'Historical Meep omitted the group velocity sign for backward E/H flux. Commit 72e9264 corrected it. No phase offset or calibration fit is applied to either comparison. The current reflection phase disagreement remains larger than the preregistered tolerance.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('state','protocol','current-meep','historical-meep','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    result=audit(args.state,args.protocol,args.current_meep,args.historical_meep)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
