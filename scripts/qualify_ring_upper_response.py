"""Recover the embedded upper-half complex two-port and validate its two physical holdouts."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.loaded_ring_direction import FRACTIONS,ORDER as BASE_ROLES,SIDES,WAVELENGTHS
from scripts.loaded_ring_direction_analysis import modes,regions,stage_data
from scripts.loaded_ring_x_registration import ROOT,digest,key,read
from scripts.ring_upper_response import ORDER,PROTOCOL,configuration
from scripts.upper_ring_reciprocity import qualify as qualify_reaction
from scripts.upper_ring_guide_transfer import qualify as qualify_upper_guides
from scripts.upper_ring_network import complex_list,holdout,identify,measure_tangent

CROPS=(0,4)
WINDOWS=(0,1,2)
FULL=(0,2)
STUDIES={'dual':('dual-left','dual-right','dual-notch-left'),'bare':('bare-left','bare-right','bare-notch-left')}
SOURCE_COMMIT='6d1d3d26d65c036a3c500977939f9b442cba9b2e'
SOURCE_SHA='ff4591387409c9c5f7a06b7bc5aa1e59980002eeaa4bdac9da991ffd099e3cd6'


def serial(value):
    if isinstance(value,dict):return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serial(v) for v in value]
    if isinstance(value,np.ndarray):return complex_list(value) if np.iscomplexobj(value) else serial(value.tolist())
    if isinstance(value,(complex,np.complexfloating)):return complex_list(value)
    if isinstance(value,(np.bool_,bool)):return bool(value)
    if isinstance(value,(int,np.integer)):return int(value)
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    return value


def hardware(data,name,stage):
    resources=json.loads((data/(name+'-resource.json')).read_bytes())
    perf=stage['performance'];timing={k:perf[k] for k in ('acquisition_id','device_kind','grid_shape','cells','steps','spacing_um',
        'dt_seconds','simulated_time_fs','compile_seconds','synchronized_step_seconds','step_batches','cuda_event_elapsed_seconds',
        'kernel_active_seconds','kernel_timing_note','million_cell_steps_per_second')}
    timing.update(worker_wall_s=resources['worker_wall_s'],pre_run_MiB=resources['pre_run_MiB'],post_run_MiB=resources['post_run_MiB'])
    traces=[]
    for p in data.glob(name+'*.telemetry.json'):
        row=json.loads(p.read_bytes())
        if row['returncode']==0 and row.get('stage_sha256')==resources['stage_sha256']:traces.append((p,row))
    if traces:
        p,tr=max(traces,key=lambda v:len(v[1]['samples']))
        timing['sampled_hardware_sha256']=digest(p);timing['hardware_sample_count']=len(tr['samples']);ranges={}
        for j,field in enumerate(tr['fields'][1:],1):
            v=[s[j] for s in tr['samples'] if s[j] is not None];ranges[field]=[min(v),max(v)] if v else None
        timing['sampled_ranges']=ranges;timing['hardware_sampling_errors']=tr['errors']
    else:timing['hardware_sampling_errors']=['No completed sampling log matches this exact physical acquisition.']
    return timing


def load_fields(data,prior,baseline,certificate):
    geometry=json.loads(certificate.read_bytes());observations,identities,times=stage_data(prior)
    if digest(data/'registered-numerics.zip')!=SOURCE_SHA:raise ValueError('Wrong immutable upper-half solver source.')
    with ZipFile(data/'registered-numerics.zip') as z:manifest=json.loads(z.read('frozen-manifest.json'))
    geometry_sha=digest(certificate)
    if geometry['protocol_sha256']!=digest(PROTOCOL):raise ValueError('Different upper-half scientific protocol.')
    source_halos=json.loads((ROOT/'docs/verification/ring-upper-source-halos.json').read_bytes())
    if source_halos['certificate_sha256']!=geometry_sha:raise ValueError('The independently audited source halos refer to a different geometry.')
    live={'dual-left':observations['ring']};info={};timing={}
    original=live['dual-left'][0]
    for role in ORDER:
        mp=data/(role+'.json');rf=data/(role+'-resource.json');npz=data/(role+'.npz')
        m=json.loads(mp.read_bytes());r=json.loads(rf.read_bytes())
        audit=source_halos['cases'][role];source=audit['apertures'][audit['actual_drive']]
        if m['source_material_hash']!=source['source_diagonal_sha256'] or m['config']['source_grid_start']!=source['start']:
            raise ValueError('Native source optics differ from the audited physical source plane.')
        if m['config']!=configuration(role) or m['material_sha256']!=geometry['cases'][role]['material_sha256']:
            raise ValueError('Upper device geometry or model identity differs.')
        if digest(npz)!=m['arrays_sha256'] or r['stage_sha256']!=digest(mp) or r['geometry_certificate_sha256']!=geometry_sha:
            raise ValueError('Invalid native field receipt.')
        if (m['performance']['platform']!='gpu' or 'NVIDIA' not in m['device_name'] or m['performance']['steps']!=111966
            or m['performance']['grid_shape']!=original['performance']['grid_shape'] or m['performance']['dt_seconds']!=original['performance']['dt_seconds']):
            raise ValueError('Incompatible native stepping, physical grid, or device.')
        if m['versions']!=original['versions'] or m['device_name']!=original['device_name'] or any(manifest['files'][p]!=h for p,h in m['sources'].items()):
            raise ValueError('Native solver installation or numerical source changed.')
        with np.load(npz,allow_pickle=False) as file:a=dict(file)
        reference=live['dual-left'][1]
        for name in ('surface_component','surface_grid_indices','surface_grid_sizes','surface_sample_dt_um_c','surface_time_cut_indices',
                     'surface_wavelength_um','surface_window_fraction','surface_x_um','surface_y_um','surface_z_um','time_um_c'):
            if not np.array_equal(a[name],reference[name]):raise ValueError('Curved-state location, axes, sampling or duration differ: '+role+'/'+name)
        if not np.isfinite(a['surface_EH_y']).all():raise ValueError('Nonfinite tangential fields: '+role)
        a['sides']=m['config']['observer_sides']
        if tuple(a['sides'])!=tuple(SIDES) or m['plane_material_hash'][:2]!=original['plane_material_hash'][:2]:
            raise ValueError('Side order or lower-bus TE modal material changed.')
        live[role]=(m,a)
        info[role]=dict(stage_sha256=digest(mp),field_sha256=m['arrays_sha256'],resource_sha256=digest(rf),material_sha256=m['material_sha256'],
            source_waveform=m['source_waveform'],source_material_sha256=m['source_material_hash'],source_neff=m['source_neff'])
        timing[role]=hardware(data,role,m)
    for direction in ('left','right'):
        drives=[m for role,(m,_) in live.items() if role.endswith(direction)]
        if len({json.dumps([m['source_material_hash'],m['source_waveform'],m['source_profile_hash']],sort_keys=True) for m in drives})!=1:
            raise ValueError('Same-direction lower source material, profile or Yee timing changed.')
    if len({m['performance']['acquisition_id'] for m,_ in live.values()})!=len(live):raise ValueError('Duplicate native acquisition.')
    if original['material_sha256']!=live['dual-right'][0]['material_sha256']:raise ValueError('The two dual-bus source columns have different geometry.')
    for name in ('dual','bare'):
        a=geometry['cases'][name+'-right'];b=geometry['cases'][name+'-notch-left']
        if (a['upper_tensor_sha256'],a['upper_links_sha256'])!=(b['upper_tensor_sha256'],b['upper_links_sha256']):raise ValueError('Remote lower-notch changed the embedded upper system.')
    ref_meta,rp=read(baseline,key(20,'bottom-reference'))
    with np.load(rp,allow_pickle=False) as ref:max_reference=np.max(abs(modes(ref,np.linspace(1.5,1.6,201))[:,:,0,0]),axis=1)
    return observations,live,identities,info,timing,max_reference,ref_meta['arrays_sha256']


def external(live,max_reference):
    sampled={}
    for role,(m,a) in live.items():
        channels=modes(a,WAVELENGTHS);port=m['config']['ports'][0]
        inward=int(port['inward_sign']<0);inc=channels[:,:,0,inward]
        outgoing={};incoming={}
        for j,plane in enumerate(m['config']['ports']):
            right=plane['start'][0]>m['config']['geometry']['shape'][0]//2
            upper=plane['start'][1]>m['config']['geometry']['shape'][1]//2
            label=('upper' if upper else 'lower')+('_right' if right else '_left')
            outgoing[label]=channels[:,:,j,0 if right else 1]/inc
            incoming[label]=channels[:,:,j,1 if right else 0]/inc
        sampled[role]=(inc,abs(inc)/max_reference[:,None],outgoing,incoming)
    return sampled


def observations_at(k,crop,w,live,refs,external_data):
    samples={};cross={}
    for role,(_,a) in live.items():
        inc=external_data[role][0][w,k];samples[role]={}
        for side in SIDES:
            if not np.isfinite(inc) or abs(inc)<=1e-25:
                samples[role][side]=dict(usable=False,healthy=False,reason='unresolved external incident')
                continue
            fed=[regions(refs[side+'-'+s][1],side,crop,w,k) for s in ('plus','minus')]
            measure=measure_tangent(regions(a,side,crop,w,k)/inc,*fed)
            samples[role][side]=measure
            if measure['usable']:
                if side in cross and abs(cross[side]-measure['cross'])>1e-13:raise ValueError('State gauge or metric differs across the devices.')
                cross[side]=measure['cross']
    return samples,np.array([cross.get(s,np.nan) for s in SIDES])


def matrices_at(cases,samples,cross,method):
    left,right,remote=cases
    if not all(samples[k][s]['usable'] for k in cases for s in SIDES):return dict(usable=False,reason='unresolved tangent representation')
    # Rows are physical east/west tangent sites. Columns are independent left/right lower drives.
    inputs=np.array([[samples[k][s][method][0] for k in (left,right)] for s in SIDES])
    outputs=np.array([[samples[k][s][method][1] for k in (left,right)] for s in SIDES])
    result=identify(inputs,outputs,cross)
    result.update(training_inputs=inputs,training_outputs=outputs)
    if result['usable']:
        a=np.array([samples[remote][s][method][0] for s in SIDES])
        b=np.array([samples[remote][s][method][1] for s in SIDES])
        result['holdout']=holdout(result['U'],a,b,inputs);result['holdout']['input']=a
        if 'complex_error_per_input' not in result['holdout']:
            result.update(usable=False,reason='unresolved independent holdout excitation')
    return result


def qualify_family(name,points,externals,k):
    left,right,remote=STUDIES[name];rows=[d[name] for d in points.values()]
    first=points[FULL][name]['power_form'];cases=(left,right,remote)
    gates={'all_spatial_direction_fits_healthy':all(v['samples'][c][s]['healthy'] for v in points.values() for c in cases for s in SIDES),
           'all_incident_signals_resolved':all(min(externals[c][1][:,k])>=.03 for c in cases),
           'left_right_incident_balance':bool(np.all((.95<=abs(externals[right][0][:,k]/externals[left][0][:,k]))&
                                                    (abs(externals[right][0][:,k]/externals[left][0][:,k])<=1.05))),
           'identified_in_all_windows':all(r[t]['usable'] for r in rows for t in ('power_form','positive_joint'))}
    if not gates['identified_in_all_windows']:return dict(gates=gates,qualified=False)
    allfits=[r[t] for r in rows for t in ('power_form','positive_joint')]
    gates['condition_and_input_norms']=all(r['acquisition_gate'] for r in allfits)
    gates['signed_subspace_passivity']=all(r['passivity_gate'] for r in allfits)
    gates['remote_heldout_prediction']=all(r['holdout']['qualified'] for r in allfits)
    u=first['U'];independent=max(np.max(abs(q['power_form']['U']-q['positive_joint']['U'])) for q in rows)
    # Pairwise variation bounds every pair of declared windows and crops, including the two extremes.
    primary=np.asarray([q['power_form']['U'] for q in rows]);secondary=np.asarray([q['positive_joint']['U'] for q in rows])
    drift=max(np.max(abs(z[:,None]-z[None,:])) for z in (primary,secondary))
    power_drift=max(np.max(np.ptp(abs(z)**2,axis=0)) for z in (primary,secondary))
    gates.update(extractor_agreement=bool(independent<=.025),complex_window_aperture=bool(drift<=.035),
                 power_window_aperture=bool(power_drift<=.025))
    held=[r['holdout'] for r in allfits]
    bounds=dict(max_heldout_error=max(r['complex_error_per_input'] for r in held),max_extractor_change=independent,max_window_change=drift)
    return dict(gates=gates,qualified=all(gates.values()),U=u,positive_joint_U=points[FULL][name]['positive_joint']['U'],
          max_power_window_change=power_drift,empirical_amplitude_bounds=bounds,minimum_signed_passivity_eigenvalue=min(min(r['passivity_eigenvalues']) for r in allfits),
          minimum_tangent_drive_norm=min(min(r['incident_normalized_input_norm']) for r in allfits),max_condition=max(r['raw_condition'] for r in allfits),
          max_normalized_condition=max(r['unit_column_condition'] for r in allfits),minimum_holdout_sine=min(min(r['sine_distance_to_training']) for r in held),
          max_holdout_power_error=max(r['max_power_error_per_input'] for r in held),primary_holdout=first['holdout'])


def compare(families):
    if any('U' not in v for v in families.values()):return dict(qualified=False,classification='unresolved upper matrix')
    dual,bare=[families[name] for name in ('dual','bare')];delta=dual['U']-bare['U']
    floor=max(.005,*[v for family in families.values() for v in family['empirical_amplitude_bounds'].values()])
    eligible=all(v['qualified'] for v in families.values())
    locations={}
    for i,side in enumerate(SIDES):
        base=bare['U'][i,i];change=delta[i,i];loaded=dual['U'][i,i]
        visible_bare=eligible and abs(base)>3*floor;visible_bus=eligible and abs(change)>3*floor
        category='unresolved'
        if visible_bare and visible_bus:
            category='comparable'
            if abs(base)>3*abs(change):category='bare upper dominates'
            if abs(change)>3*abs(base):category='upper bus intervention dominates'
        interference=2*np.real(base.conjugate()*change)
        if not np.isclose(abs(loaded)**2,abs(base)**2+abs(change)**2+interference,rtol=1e-13,atol=1e-14):raise ValueError('Coherent complex power identity failed.')
        locations[side]=dict(bare=base,added_bus_effect=change,loaded=loaded,bare_return_power=abs(base)**2,
            squared_change=abs(change)**2,interference=interference,total_return_power=abs(loaded)**2,
            bare_resolved=visible_bare,bus_effect_resolved=visible_bus,classification=category,
            relative_change_phase_vs_bare_rad=float(np.angle(change*base.conjugate())) if visible_bare and visible_bus else None)
    return dict(qualified=eligible,delta_U=delta,empirical_complex_amplitude_floor=floor,three_times_floor=3*floor,by_side=locations)


def run(data,prior,baseline,certificate,output):
    refs,live,ids,new,times,reference_max,ref_sha=load_fields(data,prior,baseline,certificate)
    externals=external(live,reference_max);results=[];full={}
    for k,wave in enumerate(WAVELENGTHS):
        points={}
        for crop in CROPS:
            for w in WINDOWS:
                samples,cross=observations_at(k,crop,w,live,refs,externals)
                point={'samples':samples,'g_cross':cross}
                for name,cases in STUDIES.items():
                    point[name]={title:matrices_at(cases,samples,cross,method) for title,method in
                                 [('power_form','flux_coefficients'),('positive_joint','positive_coefficients')]}
                points[crop,w]=point
        families={name:qualify_family(name,points,externals,k) for name in STUDIES}
        exterior={role:{p:vec[-1,k] for p,vec in ext.items()} for role,(_,_,ext,_) in externals.items()}
        guide,guide_full=qualify_upper_guides(points,externals,k,families['dual']['qualified'])
        reaction={};reaction_full={}
        for name,cases in STUDIES.items():
            reaction[name],reaction_full[name]=qualify_reaction(name,cases,points,refs,live,externals,k,families[name]['qualified'])
        results.append(dict(wavelength_nm=1000*wave,families=families,comparison=compare(families),upper_guided_transfer=guide,reciprocity=reaction,external_outgoing_over_incident=exterior))
        full[f'{wave:.12f}']={'tangent':points,'external_guides':guide_full,'reciprocity':reaction_full}
    detailed=data/'upper-network-per-fit.json'
    detailed.write_text(json.dumps(serial(full),separators=(',',':'),allow_nan=False)+'\n')
    evidence=dict(schema='isophotonix-embedded-upper-two-port-v1',source_commit=SOURCE_COMMIT,native_source_sha256=SOURCE_SHA,
        analysis_sources={p:digest(ROOT/p) for p in ('scripts/qualify_ring_upper_response.py','scripts/upper_ring_network.py','scripts/upper_ring_guide_transfer.py','scripts/upper_ring_reciprocity.py','scripts/loaded_ring_direction_analysis.py')},
        supplement_sha256=digest(ROOT/'docs/verification/ring-upper-guide-transfer-protocol.json'),
        reciprocity_protocol_sha256=digest(ROOT/'docs/verification/ring-upper-reciprocity-protocol.json'),
        protocol_sha256=digest(PROTOCOL),geometry_sha256=digest(certificate),
        all_source_halos_sha256=digest(ROOT/'docs/verification/ring-upper-source-halos.json'),native_straight_reference_sha256=ref_sha,
        previous_native_ids=ids,new_native_ids=new,new_native_timings=times,
        new_cuda_seconds=sum(t['cuda_event_elapsed_seconds'] for t in times.values()),new_worker_wall_seconds=sum(t['worker_wall_s'] for t in times.values()),
        complex_encoding='[real,imaginary]; rows and columns ordered east, west. Incoming +y, outgoing -y on both upper-facing ports.',
        external_scope='Actual outgoing guided phasor divided by the incoming projection at the driven lower port, with native 1550-centered wavelength-interpolated basis; launch-side outgoing includes the residual background return.',
        local_details=dict(name=detailed.name,bytes=detailed.stat().st_size,sha256=digest(detailed)),observations=results)
    # Keep every complex diagnostic and fitted field locally. The public receipt keeps every gate,
    # both native matrices, timing, empirical error levels and external observed coefficients.
    complete=data/'upper-network-complete.json'
    complete.write_text(json.dumps(serial(evidence),separators=(',',':'),allow_nan=False)+'\n')
    evidence['local_complete_receipt']=dict(name=complete.name,bytes=complete.stat().st_size,sha256=digest(complete))
    for row in results:
        for family in row['families'].values():
            family.pop('primary_holdout',None)
        for family in row['reciprocity'].values():
            family.pop('full_final_reaction_pairs',None)
    output.write_text(json.dumps(serial(evidence),separators=(',',':'),allow_nan=False)+'\n')
    print('Qualified upper interventions',sum(v['comparison']['qualified'] for v in results),'of',len(results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','prior','baseline','certificate','output'):p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args();run(a.data,a.prior,a.baseline,a.certificate,a.output)
