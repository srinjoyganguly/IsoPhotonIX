"""Check and reduce the native FDTDX GPU straight-guide registration study."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.curved_ring_coupler import file_sha, tempfile_file
from scripts.straight_registration import PROTOCOL, WAVELENGTHS, all_cases, case_name, configuration

ROOT = Path(__file__).resolve().parents[1]
INTERVALS = ((0,1),(1,2),(0,2))
ACCOUNTING = ('compile_seconds','synchronized_step_seconds','cuda_event_elapsed_seconds','wall_s')


def project(traces, times, wavelengths, fraction):
    """Power-wave amplitudes at the two native basis frequencies; no spectral interpolation."""
    stop=int(len(times)*fraction)
    if stop < 3 or traces.shape != (len(times),3,len(wavelengths),2):
        raise ValueError('Three synchronized forward/backward modal planes are required.')
    t=times[:stop]
    if t[0]<=0 or not np.allclose(np.diff(t),t[0],rtol=1e-10,atol=1e-12):
        raise ValueError('Modal traces must be uniformly sampled with an explicit first sample.')
    phase=np.exp(2j*np.pi*t[:,None]/np.asarray(wavelengths))
    amplitudes=np.einsum('tw,tpwd->wpd',phase,traces[:stop])*t[0]
    if not np.all(np.isfinite(amplitudes)) or np.any(np.abs(amplitudes[:,:,0])<1e-12):
        raise ValueError('Nonfinite or vanishing forward modal amplitude.')
    return amplitudes


def interval_indices(values, prior, wavelength, plane_um):
    """Choose an optical cycle using only the independent transverse-mode estimate."""
    indices=[]; residuals=[]; powers=[]; phases=[]; turns=[]
    for first,last in INTERVALS:
        distance=plane_um[last]-plane_um[first]
        if distance<=0:
            raise ValueError('Longitudinal monitor positions must increase along the launch.')
        ratio=values[last,0]/values[first,0]
        angle=float(np.angle(ratio))
        expected=2*np.pi*prior*distance/wavelength
        turn=int(np.rint((expected-angle)/(2*np.pi)))
        phase=angle+2*np.pi*turn
        indices.append(float(phase*wavelength/(2*np.pi*distance)))
        residuals.append(float(phase-expected))
        powers.append(float(abs(ratio)**2))
        phases.append(float(phase))
        turns.append(turn)
    return dict(n_eff=indices[-1],indices=indices,branch_residual_rad=residuals,power=powers,
                phase_rad=phases,branch_turns=turns,
                backward_to_forward_power=(np.abs(values[:,1]/values[:,0])**2).tolist())


def analyze_stage(raw,case,scale,protocol,*,stem=None,expected=None):
    vendor,mesh,axis,fraction=case
    stem=stem or case_name(*case)
    js=raw/(stem+'.json')
    npz=raw/(stem+'.npz')
    record=json.loads(js.read_bytes())
    expected=json.loads(json.dumps(expected if expected is not None else configuration(*case,scale)))
    if record['config']!=expected or record['arrays_sha256']!=file_sha(npz):
        raise ValueError(f'Failed identity/integrity check: {stem}.')
    performance=record['performance']
    if (performance['platform']!='gpu' or 'NVIDIA' not in record['device_name']
            or performance['device_kind']!=record['device_name'] or performance['cuda_event_elapsed_seconds'] is None
            or performance['cuda_event_elapsed_seconds']<=0 or len(set(record['plane_material_hash']))!=1):
        raise ValueError(f'Invalid device timing or monitors with different materials: {stem}.')
    if record['sources'][PROTOCOL]!=file_sha(ROOT/PROTOCOL):
        raise ValueError(f'Protocol digest differs in {stem}.')
    with np.load(npz,allow_pickle=False) as data:
        t=data['time_um_c']; traces=data['projections']; mode=data['neff']
        wave=data['basis_wavelengths_um']
        np.testing.assert_array_equal(wave,WAVELENGTHS)
        np.testing.assert_allclose(mode, np.broadcast_to(mode[:1],mode.shape),rtol=0,atol=0)
        full=project(traces,t,wave,1.)
        early=project(traces,t,wave,.8)
    g=expected['geometry']
    sign=expected['ports'][0]['inward_sign']
    physical_planes=[p['native_um'][g['axis']] for p in expected['ports']]
    planes=[sign*x for x in physical_planes]
    if sign<0:
        full=full[:,:,::-1]
        early=early[:,:,::-1]
    gates=protocol['per_case_gates']
    observations=[]
    for i,w in enumerate(wave):
        row=interval_indices(full[i],mode[0,i],w,planes)
        short=interval_indices(early[i],mode[0,i],w,planes)
        phase_change=abs(row['phase_rad'][-1]-short['phase_rad'][-1])
        scaled=phase_change*np.pi*g['radius_um']/(planes[-1]-planes[0])
        power_error=max(abs(p-1.) for q in (row,short) for p in q['power'])
        backward=max(v for q in (row,short) for v in q['backward_to_forward_power'])
        branch_error=max(abs(v) for q in (row,short) for v in q['branch_residual_rad'])
        adjacent=max(abs(q['phase_rad'][0]-q['phase_rad'][1]) for q in (row,short))
        edge=max(plane[i] for plane in record['mode_edge_fraction'])
        te=min(plane[i] for plane in record['quasi_te_fraction'])
        tests=dict(power=power_error<=gates['reference_power_error'],
                   backward=backward<=gates['max_backward_to_forward_power'],
                   branch=branch_error<=gates['max_branch_residual_rad'],
                   segments=adjacent<=gates['max_segment_phase_difference_rad'],
                   aperture=edge<=gates['max_aperture_edge_electric_fraction'],
                   guided_te=te>=gates['minimum_quasi_TE_electric_fraction'] and
                   max(g['top_index'],g['substrate_index'])<row['n_eff']<g['silicon_index'],
                   time=phase_change<=gates['max_longitudinal_time_window_phase_change_rad']
                   and scaled<=gates['max_half_ring_time_window_phase_change_rad'])
        observations.append(dict(wavelength_um=float(w),**row,qualified=all(tests.values()),checks=tests,
            native_mode_prior_n_eff=float(mode[0,i]),early_n_eff=short['n_eff'],
            temporal_delta_phase_rad=float(phase_change),temporal_half_ring_delta_phase_rad=float(scaled),
            segment_phase_disagreement_rad=adjacent,max_power_error=power_error,
            max_backward_to_forward_power=backward,aperture_edge_fraction=edge,quasi_te_fraction=te,
            straight_mode_reference_signed_index_error=row['n_eff']-1.9325164936753623 if
                vendor=='lumerical' and i==0 else None))
    return dict(name=stem,vendor=vendor,mesh=mesh,axis=axis,offset_cells=fraction,selected_duration_scale=scale,
                observations=observations,terminal_planes_um=physical_planes,propagation_sign=sign,half_ring_length_um=float(np.pi*g['radius_um']),
                timing={**performance,'wall_s':record['wall_s']},
                native_json=js.name,native_json_sha256=file_sha(js),
                native_npz=npz.name,native_npz_sha256=record['arrays_sha256'],
                plane_material_sha256=record['plane_material_hash'][0],material_volume_sha256=record['material_sha256'],
                source_profile_sha256=record['source_profile_hash'],sources=record['sources'],
                versions=record['versions'],device=record['device_name'])


def needs_longer(row):
    return any(not item['checks']['time'] for item in row['observations'])


def prefix_test(raw,longer,stem):
    with np.load(raw/(stem+'.npz'),allow_pickle=False) as a,np.load(longer/(stem+'.npz'),allow_pickle=False) as b:
        n=len(a['time_um_c'])
        np.testing.assert_array_equal(a['time_um_c'],b['time_um_c'][:n])
        delta=a['projections']-b['projections'][:n]
        return dict(samples=n,bit_identical=bool(np.array_equal(a['projections'],b['projections'][:n])),
                    relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(a['projections'])))


def analyze(raw):
    protocol=json.loads((ROOT/PROTOCOL).read_bytes())
    rows=[]; stages=[]; originals=[]; acquisitions=set(); source_sets={}
    for case in all_cases():
        row=analyze_stage(raw,case,1,protocol)
        stages.append(row['timing'])
        if needs_longer(row):
            originals.append(row)
            row=analyze_stage(raw/'duration-x2',case,2,protocol)
            row['overlapping_native_history']=prefix_test(raw,raw/'duration-x2',row['name'])
            if row['overlapping_native_history']['relative_l2']>1e-5:
                raise ValueError('Longer calculation failed to reproduce the nominal window.')
            stages.append(row['timing'])
        rows.append(row)
    for row in rows+originals:
        identity=row['timing']['acquisition_id']
        if identity in acquisitions:
            raise ValueError('Duplicate native acquisition identity.')
        acquisitions.add(identity)
        for key,value in row.pop('sources').items():
            if key in source_sets and source_sets[key]!=value:
                raise ValueError(f'Source {key} changed during acquisition.')
            source_sets[key]=value
    if len({json.dumps(q['versions'],sort_keys=True) for q in rows+originals})!=1:
        raise ValueError('Native worker versions changed during acquisition.')
    summary=dict(acquisitions=len(acquisitions),qualified_observations=sum(
        o['qualified'] for r in rows for o in r['observations']),
        cell_steps=sum(t['cells']*t['steps'] for t in stages),
        **{k:sum(t[k] for t in stages) for k in ACCOUNTING})
    return dict(schema=1,protocol_sha256=file_sha(ROOT/PROTOCOL),numerical_sources=source_sets,
                observables='The primary index is from forward complex amplitudes at planes -1 and +1 um. '
                    'Interval arrays correspond to -1→0, 0→1 and -1→1 um, respectively. '
                    'The mode eigensolve supplies the integer branch. A failed source/measurement mask excludes an index from comparisons.',
                summary=summary,cases=rows,originals_followed_by_extension=originals)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',required=True,type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--list-extensions',action='store_true')
    args=parser.parse_args()
    if args.list_extensions:
        protocol=json.loads((ROOT/PROTOCOL).read_bytes())
        for case in all_cases():
            if needs_longer(analyze_stage(args.raw,case,1,protocol)):
                print(*case)
    elif args.output:
        report=analyze(args.raw)
        with tempfile_file(args.output,'w') as stream:
            json.dump(report,stream,allow_nan=False,separators=(',',':'))
            stream.write('\n')
    else:
        parser.error('Specify --output or --list-extensions.')
