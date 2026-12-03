"""Rank physical registration sensitivity while preserving each native S column and failed gate."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.loaded_ring_x_registration import PROTOCOL,ROLES,archive,digest,key,read
from scripts.loaded_ring_x_spectra import CHANNELS,EXACT_ANSYS,MODE_WAVELENGTH,WAVES,extract,native,peaks,straight

OFFSETS=('zero','plus-half','minus-half')
SPECIAL=[int(np.argmin(abs(WAVES-x))) for x in (MODE_WAVELENGTH,1.55,EXACT_ANSYS)]


def ranges(mask):
    pad=np.r_[False,mask,False].astype(int)
    return np.stack((np.flatnonzero(np.diff(pad)==1),np.flatnonzero(np.diff(pad)==-1)-1),axis=1).tolist()


def vendor_basis(data,mesh,project):
    from scripts.phase_ring_basis import central_overlaps,project_modes
    r,path=read(data,key(mesh,'bottom-reference'))
    with np.load(path,allow_pickle=False) as a:
        basis={'basis_wavelength_um':a.get('projection_wavelengths_um',np.array([1.49,1.52,1.55,1.58,1.61]))}
        for i in range(4):
            for k in 'EH':basis[f'device_basis_{k}_{i}']=a[f'basis_{k}_{i}']
    return central_overlaps(project_modes(project),r['config']['geometry'],basis)


def channel_comparison(native_s,file_s,mask,phase_mask):
    p=abs(native_s)**2;external=abs(file_s)**2
    dp=p-external;phase=np.angle(native_s*file_s.conj())
    return {name:{'power_qualified_count':int(mask[:,c].sum()),
                  'mean_abs_power_residual':float(abs(dp[mask[:,c],c]).mean()) if mask[:,c].any() else None,
                  'rms_power_residual':float(np.sqrt(np.mean(dp[mask[:,c],c]**2))) if mask[:,c].any() else None,
                  'absolute_phase_eligible_ranges':ranges(phase_mask[:,c]),
                  'absolute_phase_within_0p10_ranges':ranges(phase_mask[:,c]&(abs(phase[:,c])<=.10)),
                  'selected':[{'wavelength_um':float(WAVES[i]),'native_power':float(p[i,c]),'file_power':float(external[i,c]),
                               'signed_power_difference':float(dp[i,c]),'power_valid':bool(mask[i,c]),
                               'signed_phase_residual_rad':float(phase[i,c]) if phase_mask[i,c] else None} for i in SPECIAL]}
            for c,name in enumerate(CHANNELS)}


def temporal_failure(row):
    ix=[int(np.argmin(abs(WAVES-1.55))),int(np.argmin(abs(WAVES-EXACT_ANSYS)))]
    peak=peaks(row)[1];ix.append(int(np.argmin(abs(WAVES-peak['wavelength_um']))))
    return bool(np.any(row['power_window_error'][ix,2]>.02) or np.any(row['complex_window_error'][ix,2]>.03)
                or peak['window_position_span_nm']>.3000000001 or peak['window_power_span']>.02)


def summarize(data,public,output,spectra):
    from scripts.phase_component_comparison import optical_sfile
    fsp=public/'ansys-loaded-ring.fsp';file=public/'ansys-four-port.txt'
    source,source_phase,source_inside=optical_sfile(file,'ring',WAVES)
    cases={};fixed={};all_stages={};summaries={};groups={};group_masks={}
    for mesh in (20,24):
        lower=native(data,mesh,'bottom-reference');upper=native(data,mesh,'top-reference')
        bottom,top=straight(lower),straight(upper)
        fb,ft=[straight(dict(s,signals=s['fixed_signals'])) for s in (lower,upper)]
        all_stages[lower['receipt']['config']['name']]=lower['receipt']
        all_stages[upper['receipt']['config']['name']]=upper['receipt']
        mode=vendor_basis(data,mesh,fsp)
        gauge=all(x['overlap_magnitude']>=.99 and abs(x['overlap_phase_rad'])<=.02
                  and x['native_aperture_to_full_filed_power']>=.95 for x in mode)
        original,_=archive(mesh);ref=original['vendor_comparison']['published_drop_resonances'][1]
        for pos in OFFSETS:
            device=native(data,mesh,pos);name=key(mesh,pos)
            m=device['receipt']
            if m['basis_sha256']!=lower['receipt']['basis_sha256']:
                raise ValueError('Actual four-port basis differs from matched reference.')
            row=extract(device,bottom,top)
            fr=extract(dict(device,signals=device['fixed_signals']),fb,ft)
            cases[mesh,pos]=row;fixed[mesh,pos]=fr;all_stages[name]=m
            pmask=fr['power_valid']&source_inside[:,None]
            phmask=fr['phase_valid']&source_phase&gauge
            peak=peaks(row);w=peak[1]['wavelength_um']
            center_ix=int(np.argmin(abs(WAVES-w)))
            pk=peak[1]['drop_power']
            g=m['config']['geometry']
            summaries[name]={'physical_x_shift_um':g['ring_x_shift_cells']/mesh,
                'actual_pml_thickness_um':g['pml']/mesh,'actual_port_aperture_um':2*g['half_ap']/mesh,
                'source_x_um':(g['source_x']-g['shape'][0]/2)/mesh,
                'native_port_x_um':m['native_port_planes_x_um'],'comparison_port_abs_x_um':3.85,
                'numerical_stability':row['stability'],'native_peaks':peak,
                'FSR_nm':[float(1000*(peak[j+1]['wavelength_um']-peak[j]['wavelength_um'])) for j in (0,1)],
                'reference_all_phase_branches_valid_ranges':ranges(bottom['valid']&top['valid']),
                'central_peak_nearest_source_peak_nm':1000*(w-ref['read_peak_um']),
                'central_peak_height_minus_public':pk-ref['read_peak_power'],
                'central_fixed_mode_drop_at_native_peak':float(fr['power'][-1,center_ix,2]),
                'power_valid_ranges':{k:ranges(row['power_valid'][:,i]) for i,k in enumerate(CHANNELS)},
                'phase_valid_ranges':{k:ranges(row['phase_valid'][:,i]) for i,k in enumerate(CHANNELS)},
                'primary_time_extension_trigger':temporal_failure(row),
                'commercial_fixed_profile_check':{'native_mode_projection_wavelength_um':MODE_WAVELENGTH,'native_project_mode_checks':mode,
                    'vendor_plane_x_abs_um':4.2,'all_four_basis_checks':gauge,
                    'note':'Single central TE spatial profile throughout the file band, direct reported three-column phase in the filed port convention, no fitted phase offset. Modal overlap is checked on all native apertures. Source-file interpolation uses frequency.',
                    'channels':channel_comparison(fr['s_vendor_planes'][-1],source,pmask,phmask)},
                'archived_zero_8sigma_context':None}
            if (data/(key(mesh,pos,2)+'.json')).exists():
                longer=native(data,mesh,pos,2);later=extract(longer,bottom,top)
                lm=longer['receipt'];all_stages[lm['config']['name']]=lm
                summaries[name]['extended_duration_diagnostic']={
                    'native_acquisition':lm['config']['name'],'peaks':peaks(later),'stability':later['stability'],
                    'central_time_trigger_after_extension':temporal_failure(later),
                    'initial_vs_extended_max_power_change_by_channel':abs(later['power'][-1]-row['power'][-1]).max(axis=0).tolist(),
                    'central_initial_vs_extended_signed_power_changes':(later['power'][-1,SPECIAL]-row['power'][-1,SPECIAL]).tolist(),
                    'common_initial_vs_extended_valid_ranges':{c:ranges(row['power_valid'][:,i]&later['power_valid'][:,i]) for i,c in enumerate(CHANNELS)},
                    'scope':'This one matched initial/long device tests duration. It cannot replace a missing equivalent long-duration registration pair.'}
            if pos=='zero':
                old=original['series']['lumerical']
                summaries[name]['archived_zero_8sigma_context']={'archive_sha256':m['config']['archive_sha256'],
                     'old_native_central_sample':min(original['qualified_peaks'],key=lambda v:abs(v['wavelength_um']-1.55)),
                     'comparison_on_matching_0p5nm_archived_wavelengths':{}}
                for i,k in enumerate(CHANNELS):
                    oldw=np.asarray(old['wavelength_um']);sel=(oldw>=WAVES.min())&(oldw<=WAVES.max())
                    ii=np.abs(WAVES[:,None]-oldw[None,sel]).argmin(axis=0)
                    agree=np.asarray(old['valid_bins'])[sel]&row['power_valid'][ii,i]
                    d=row['power'][-1,ii,i]-np.asarray(old[k])[sel]
                    summaries[name]['archived_zero_8sigma_context']['comparison_on_matching_0p5nm_archived_wavelengths'][k]={
                        'count':int(agree.sum()),'max_abs_power_change':float(abs(d[agree]).max()) if agree.any() else None}
        zero,plus,minus=[cases[mesh,p] for p in OFFSETS]
        s={};group_power=[];group_phase=[]
        for c,name in enumerate(CHANNELS):
            sp,sm=plus['s_shared'][-1,:,c],minus['s_shared'][-1,:,c]
            pplus,pminus,p0=[v['power'][-1,:,c] for v in (plus,minus,zero)]
            control=abs(pplus-pminus)
            power_ok=plus['power_valid'][:,c]&minus['power_valid'][:,c]&zero['power_valid'][:,c]&(control<=.01)
            angle_control=abs(np.angle(sp*sm.conj()))
            phase_ok=power_ok&plus['phase_valid'][:,c]&minus['phase_valid'][:,c]&zero['phase_valid'][:,c]&(angle_control<=.05)
            group_power.append(power_ok);group_phase.append(phase_ok)
            change=.5*(pplus+pminus)-p0
            time=np.max([v['power_window_error'][:,c] for v in (zero,plus,minus)],axis=0)
            effect=power_ok&(abs(change)>np.maximum(.02,2*np.maximum(time,control)))
            s[name]={'one_cell_power_pass_ranges':ranges(power_ok),'one_cell_phase_pass_ranges':ranges(phase_ok),
                     'power_registration_effect_ranges':ranges(effect),'selected':[{
                         'wavelength_um':float(WAVES[i]),'signed_half_minus_zero_power':float(change[i]),
                         'plus_minus_integer_cell_power_difference':float(control[i]),
                         'plus_minus_corrected_phase_difference_rad':float(angle_control[i]) if phase_ok[i] else None,
                         'power_registration_resolved':bool(effect[i]),'qualified':bool(power_ok[i])} for i in SPECIAL]}
        group_masks[mesh]=(np.stack(group_power,axis=-1),np.stack(group_phase,axis=-1))
        P=[peaks(v)[1] for v in (zero,plus,minus)]
        pw=np.asarray([v['drop_power'] for v in P]);wl=1000*np.asarray([v['wavelength_um'] for v in P])
        power_half=float(pw[1:].mean()-pw[0]);lambda_half=float(wl[1:].mean()-wl[0])
        peak_power_control=abs(pw[1]-pw[2]);peak_lambda_control=abs(wl[1]-wl[2])
        peak_pass=all(p['qualified'] for p in P) and peak_power_control<=.01 and peak_lambda_control<=.30+1e-10
        groups[str(mesh)]={'channels':s,'central_peak':{'qualified':bool(peak_pass),'native_height_range':[float(pw.min()),float(pw.max())],
             'published_height':ref['read_peak_power'],'public_height_inside_observed_range':bool(pw.min()<=ref['read_peak_power']<=pw.max()),
             'half_minus_zero_peak_height':power_half,'half_minus_zero_peak_wavelength_nm':lambda_half,
             'plus_minus_peak_height_spread':float(peak_power_control),'plus_minus_peak_wavelength_spread_nm':float(peak_lambda_control),
             'height_effect_resolved':bool(peak_pass and abs(power_half)>max(.02,2*peak_power_control,2*max(x['window_power_span'] for x in P))),
             'position_effect_resolved':bool(peak_pass and abs(lambda_half)>max(.50,2*peak_lambda_control,2*max(x['window_position_span_nm'] for x in P)))}}
    mesh_compare={}
    for pos in OFFSETS:
        a,b=cases[20,pos],cases[24,pos]
        pd=b['power'][-1]-a['power'][-1];p0=a['power_valid']&b['power_valid']
        ph=np.angle(b['s_shared'][-1]*a['s_shared'][-1].conj());p1=p0&a['phase_valid']&b['phase_valid']
        p0 &= group_masks[20][0]&group_masks[24][0]
        p1 &= group_masks[20][1]&group_masks[24][1]
        mesh_compare[pos]={k:{'power_within_0p02_after_integer_control':ranges(p0[:,c]&(abs(pd[:,c])<=.02)),
                              'matched_plane_phase_within_0p10_after_integer_control':ranges(p1[:,c]&(abs(ph[:,c])<=.1)),
                              'selected_power_deltas':[float(pd[i,c]) for i in SPECIAL],
                              'selected_phase_deltas_rad':[float(ph[i,c]) if p1[i,c] else None for i in SPECIAL]}
                            for c,k in enumerate(CHANNELS)}
    def stack(d,field):return np.array([[d[m,p][field] for p in OFFSETS] for m in (20,24)])
    np.savez_compressed(spectra,wavelength_um=WAVES,meshes=[20,24],position=list(OFFSETS),channel=list(CHANNELS),
        windows=[.8,.9,1.],native_s=stack(cases,'s_native'),common_planes_and_center_s=stack(cases,'s_shared'),
        commercial_fixed_mode_s=stack(fixed,'s_vendor_planes'),power_valid=stack(cases,'power_valid'),
        phase_valid=stack(cases,'phase_valid'),commercial_sampled_s=source,commercial_file_phase_valid=source_phase)
    if (len({json.dumps(m['numerical_sources'],sort_keys=True) for m in all_stages.values()})!=1 or
            len({json.dumps(m['versions'],sort_keys=True) for m in all_stages.values()})!=1 or
            len({m['fresh_memory_plan_sha256'] for m in all_stages.values()})!=1 or
            len({m['native']['device_name'] for m in all_stages.values()})!=1):
        raise ValueError('Registered optical acquisitions require one implementation, environment, physical GPU family and measured admission plan.')
    native_rows={}
    for n,m in all_stages.items():
        native_rows[n]={'acquisition_id':m['native']['performance']['acquisition_id'],'performance':m['native']['performance'],
            'raw_sha256':m['arrays_sha256'],'material_sha256':m['native']['material_sha256'],'basis_sha256':m['basis_sha256'],
            'source_and_offsets_sha256':m['source_and_offsets_sha256'],'numerical_sources':m['numerical_sources'],
            'pre_run_device_memory_MiB':m['pre_run_device_memory_MiB'],'admission':m['fresh_memory_admission'],
            'actual_allocator_bytes':m['jax_after_allocator_bytes'],'wall_s':m['wall_s_through_field_export']}
    if len(set(v['acquisition_id'] for v in native_rows.values()))!=len(native_rows):
        raise ValueError('A native stage identifier is duplicated.')
    report={'schema':1,'protocol_sha256':digest(PROTOCOL),'source_files':{p.name:digest(p) for p in (fsp,file)},
        'scope':'Ansys geometry, six true loaded devices and separate measured bottom/top straight controls. Local phase origin shifts use physically signed straight propagation. The Tidy3D stack differs and its previously measured direct bend mismatch is in differential-bend.json. Commercial phase comparisons use the checked single central profile. Neither a geometry offset nor a fitted spectrum alignment was selected to match the vendor.',
        'cases':summaries,'registration_comparisons':groups,'mesh_comparisons':mesh_compare,'native_acquisitions':native_rows,
        'memory_qualification':{'protocol_sha256':digest('docs/verification/loaded-ring-x-registration-memory-protocol.json'),
            'fresh_plan_sha256':next(iter(all_stages.values()))['fresh_memory_plan_sha256']},
        'time_extension_decision':json.loads((data/'duration-decision.json').read_text()) if (data/'duration-decision.json').exists() else None,
        'total_cuda_s':sum(r['performance']['cuda_event_elapsed_seconds'] for r in native_rows.values()),
        'total_wall_s':sum(r['wall_s'] for r in native_rows.values()),'portable_spectra':{'name':spectra.name,'sha256':digest(spectra),'bytes':spectra.stat().st_size,
            'native_and_common_axes':['mesh','position','window','wavelength','channel'],'mask_axes':['mesh','position','wavelength','channel']}}
    identity=report['memory_qualification']['fresh_plan_sha256']
    plans=[p for p in data.glob('*memory*.json') if digest(p)==identity]
    if len(plans)!=1:raise ValueError('Could not uniquely recover the source-identified native memory qualification.')
    fp=json.loads(plans[0].read_bytes())
    report['memory_qualification'].update(
        threshold_r24_MiB=fp['admission_required_mib'],plan_initial_free_MiB=fp['initial_free_mib'],
        native_stages={role:{k:v for k,v in m.items() if k in ('performance','allocator_peak_bytes_in_use',
            'sampled_peak_global_mib','peak_delta_used_for_estimate_mib','samples_observed','baseline_idle_used_mib')}
                       for role,m in fp['roles'].items()})
    bundle=data/'registered-numerics.zip'
    if bundle.is_file():
        report['frozen_numerical_source']={'sha256':digest(bundle),'bytes':bundle.stat().st_size,'name':bundle.name}
    output.write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('data','public','output','spectra'):p.add_argument('--'+arg,required=True,type=Path)
    a=p.parse_args();summarize(a.data,a.public,a.output,a.spectra)
