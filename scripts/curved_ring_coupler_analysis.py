"""Reconstruct the open coupler spectra and return-channel qualification from native traces."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.curved_ring_coupler import BASIS, GATES, WAVES, configuration, file_sha, spectrum, tempfile_file


def vectors(value):
    values=np.asarray(value)
    # Native traces are lossless; report arrays to 12 decimal places, well below validation tolerances.
    return np.round(values,12).tolist() if np.issubdtype(values.dtype,np.floating) else values.tolist()


def paired(a,b):
    return np.angle(a*b.conj())


def read(root,vendor,resolution,role,launch,duration_scale=1):
    stem=f'{vendor}-r{resolution}-{role}-{launch}'
    js=root/(stem+'.json'); archive=root/(stem+'.npz')
    info=json.loads(js.read_bytes())
    expected=json.loads(json.dumps(configuration(vendor,resolution,role,launch)))
    expected['duration_um_c']*=duration_scale
    if info['config']!=expected or not info['device'].startswith('cuda:') or not info['performance']['cuda_event_elapsed_seconds']:
        raise ValueError(f'Invalid hardware or configuration for {stem}')
    if info['arrays_sha256']!=file_sha(archive):raise ValueError(f'Corrupted native trace: {stem}')
    with np.load(archive,allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw['basis_wavelengths_um'],BASIS)
        if raw['projections'].shape[1:]!=(len(expected['ports']),len(BASIS),2):raise ValueError('Unexpected projection grid.')
        t=raw['time_um_c']
        if t.ndim!=1 or len(t)<3 or t[0]<=0 or not np.allclose(np.diff(t),t[0]):
            raise ValueError('Invalid native time axis.')
        if raw['projections'].shape[0]!=len(t) or raw['neff'].shape!=(len(expected['ports']),len(BASIS)):
            raise ValueError('Native time, modes, and projection grids disagree.')
        if not np.isfinite(raw['neff']).all():raise ValueError('Nonfinite mode index.')
        final=spectrum(raw);early=spectrum(raw,.8);neff=raw['neff'].copy()
        if not np.all(np.isfinite(final)) or not np.all(np.isfinite(early)):raise ValueError('Nonfinite spectral projection.')
    info['receipt_sha256']=file_sha(js)
    return info,final,early,neff


def unwrap_beta(transmission,neff,length):
    """Measured phase, with independently calculated mode index only resolving optical cycle."""
    # The unwrapped phase must follow the same integer branch over the entire band.
    phase=np.unwrap(np.angle(transmission))
    implied=2*np.pi*neff*length/WAVES
    central=len(WAVES)//2
    turns=np.rint((implied[central]-phase[central])/(2*np.pi))
    phase+=turns*2*np.pi
    residual=phase-implied
    return phase/length, np.abs(residual)<.9*np.pi, residual


def column(refdata,devdata):
    ref,rf,re,rneff=refdata
    dev,df,de,_=devdata
    keys=('launch','duration_um_c','pulse_end_um_c','basis_um','wavelength_um','geometry')
    if any(ref['config'][k]!=dev['config'][k] for k in keys) or (rf.shape != re.shape or df.shape != de.shape):
        raise ValueError('Reference and device domain, launch, duration, or spectral windows differ.')
    if not all(np.all(np.isfinite(a)) for a in (rf,re,df,de)):
        raise ValueError('Reference or device spectrum contains nonfinite data.')
    if ref['source_profile_hash']!=dev['source_profile_hash']:
        raise ValueError('Numerical launch profiles are not identical; refuse cross-source phase.')
    if ref['source_material_hash']!=dev['source_material_hash'] or abs(dev['source_neff']-ref['source_neff'])>1e-6:
        raise ValueError('Reference and device launch materials or guided modes differ.')
    if ref['sources']!=dev['sources'] or ref['versions']!=dev['versions']:raise ValueError('Source or dependency mismatch.')
    cfg=dev['config']; launch=cfg['launch']
    ports=cfg['ports']
    idx=next(i for i,p in enumerate(ports) if p['name']==launch+'_left')
    if ref['config']['ports'][0]!=ports[idx]:raise ValueError('Physical source reference planes or gauges differ.')
    if ref['plane_material_hash'][0]!=dev['plane_material_hash'][idx]:
        raise ValueError('Reference and device input plane materials differ.')
    inc=0 if ports[idx]['inward_sign']==1 else 1
    def normalized(ra,da):
        incident=ra[:,0,inc]
        if np.any(abs(incident)<np.finfo(float).tiny):raise ValueError('Vanishing reference bin.')
        values={}
        for j,p in enumerate(ports):
            outward=0 if p['inward_sign']==-1 else 1
            outgoing=da[:,j,outward].copy()
            if j==idx:outgoing-=ra[:,0,outward]
            values[p['name']]=outgoing/incident
        return values
    final=normalized(rf,df); early=normalized(re,de)
    incident=rf[:,0,inc]
    reference=rf[:,1,inc]/incident
    ref_early=re[:,1,inc]/re[:,0,inc]
    incident_ratio=df[:,idx,inc]/incident
    ratio=abs(incident_ratio)
    incident_phase_ok=abs(np.angle(incident_ratio))<=.06
    total=sum(abs(q)**2 for q in final.values())
    edge=max(np.max(dev['mode_edge_fraction']),np.max(ref['mode_edge_fraction']))
    amplitude_present=abs(incident)>=GATES['incident_relative_min']*np.max(abs(incident))
    ref_min,ref_max=GATES['reference_power']; inc_min,inc_max=GATES['incident_ratio']
    valid=(amplitude_present & (abs(reference)**2>=ref_min) & (abs(reference)**2<=ref_max)
           & (ratio>=inc_min) & (ratio<=inc_max) & (total<=GATES['collected_power_max'])
           & (edge<=GATES['modal_edge_max']))
    channels={}
    for name,s in final.items():
        early_s=early[name]; p=abs(s)**2
        pdiff=abs(p-abs(early_s)**2); delta=abs(s-early_s); phdiff=abs(paired(s,early_s))
        pv=valid & (pdiff<=GATES['early_power_change']) & (delta<=GATES['early_absolute_amplitude'])
        strong=(abs(s)>=GATES['resolved_amplitude_min']) & (abs(early_s)>=GATES['resolved_amplitude_min'])
        power_settled=(pdiff<=GATES['early_power_change']) & (delta<=GATES['early_absolute_amplitude'])
        phase_settled=phdiff<=GATES['early_phase_rad']
        qv=pv & incident_phase_ok & strong & phase_settled
        channels[name]={k:vectors(v) for k,v in dict(re=s.real,im=s.imag,power=p,power_valid=pv,phase_valid=qv).items()}
        channels[name]['early_final_absolute_amplitude_delta']=np.round(delta,8).tolist()
        channels[name]['early_final_phase_delta_rad']=np.round(phdiff,8).tolist()
        channels[name]['strong_bins_failing_window']=int(np.count_nonzero(strong & ~(power_settled & phase_settled)))
        channels[name]['appreciable_final_bins_failing_power_window']=int(np.count_nonzero((abs(s)>=GATES['resolved_amplitude_min']) & ~power_settled))
        channels[name]['max_early_final_amplitude_difference']=float(delta.max())
        channels[name]['max_early_final_power_difference']=float(pdiff.max())
    rports=ref['config']['ports']; axis=rports[0]['axis']
    distance=abs(rports[1]['native_um'][axis]-rports[0]['native_um'][axis])
    beta,bv,br=unwrap_beta(reference,np.interp(WAVES,BASIS,rneff[0]),distance)
    refmask=(amplitude_present & (abs(reference)**2>=ref_min) & (abs(reference)**2<=ref_max)
             & (abs(paired(reference,ref_early))<=GATES['early_phase_rad']) & (abs(reference-ref_early)<=GATES['early_absolute_amplitude'])
             & (np.max(ref['mode_edge_fraction'])<=GATES['modal_edge_max']))
    ref_return=rf[:,0,1-inc]/incident
    source=ports[idx]
    source_plane=source['native_um'][axis] - source['inward_sign']*.5
    return dict(channels=channels,launch_port=source['name'],launch_axis='xyz'[axis],launch_direction=source['inward_sign'],
                native_launch_plane_um=source_plane,incident_reference_plane_um=source['native_um'][axis],
                positive_transverse_e_gauge='Ey' if axis==0 else 'Ex',reference_beta_rad_um=vectors(beta),reference_beta_valid=vectors(bv & refmask),
                reference_transit_length_um=distance,mode_branch_error_rad_max=float(np.max(abs(br))),
                reference_forward_power=vectors(abs(reference)**2),reference_backward_power=vectors(abs(ref_return)**2),
                source_material_identical=True,source_profiles_bitwise_identical=dev['source_profile_hash']==ref['source_profile_hash'],
                source_reference_sha256=ref['source_profile_hash'],source_device_sha256=dev['source_profile_hash'],
                incident_amplitude_ratio=vectors(ratio),incident_ratio_re=vectors(incident_ratio.real),
                incident_ratio_im=vectors(incident_ratio.imag),secondary_incident_phase_gate_rad=.06,
                incident_phase_valid=vectors(incident_phase_ok),incident_spectral_ratio=vectors(abs(incident)/np.max(abs(incident))),
                collected_power=vectors(total),mode_edge_fraction_max=float(edge),
                native_parts={k:{f:a[f] for f in ('receipt_sha256','arrays_sha256','device','device_name','versions','wall_s','performance')}
                              for k,a in [('reference',ref),('device',dev)]})


def mirror_reciprocity(columns):
    """x mirror reverses the leg Ex gauge; transposed, mirrored cross terms differ by sign."""
    a=columns['bus']['channels']['leg_right']
    b=columns['leg']['channels']['bus_right']
    ka=np.asarray(a['re'])+1j*np.asarray(a['im'])
    kb=np.asarray(b['re'])+1j*np.asarray(b['im'])
    valid=np.asarray(a['phase_valid']) & np.asarray(b['phase_valid'])
    power=np.abs(abs(ka)**2-abs(kb)**2)
    phase=np.abs(paired(ka,-kb))
    return dict(qualified_phase_bins=int(valid.sum()),
                max_cross_power_difference=float(power.max()),
                center_cross_power_difference=float(power[len(WAVES)//2]),
                max_cross_phase_residual_rad=float(phase[valid].max()) if valid.any() else None,
                center_cross_phase_residual_rad=float(phase[len(WAVES)//2]) if valid[len(WAVES)//2] else None,
                basis_convention='The x-reflection reverses the positive Ex leg basis and preserves the positive Ey bus basis. Reciprocal mirror-related cross amplitudes are therefore compared with opposite signs.')


def mesh_comparison(rows):
    coarse,fine=rows
    result={}
    for launch in ('bus','leg'):
        result[launch]={}
        for port in coarse['columns'][launch]['channels']:
            a,b=[r['columns'][launch]['channels'][port] for r in rows]
            present=np.array(a['power_valid']) & np.array(b['power_valid'])
            resolved=np.array(a['phase_valid']) & np.array(b['phase_valid'])
            d=np.abs(np.array(a['power'])-b['power'])
            err=abs(paired(np.array(a['re'])+1j*np.array(a['im']),np.array(b['re'])+1j*np.array(b['im'])))
            result[launch][port]=dict(paired_power_bins=int(present.sum()),paired_phase_bins=int(resolved.sum()),
                power_within_2pp=int((present & (d<=GATES['mesh_power_change'])).sum()),
                phase_within_point1rad=int((resolved & (err<=GATES['mesh_phase_rad'])).sum()),
                max_power_difference=float(d[present].max()) if present.any() else None,
                max_phase_difference_rad=float(err[resolved].max()) if resolved.any() else None)
    # Separates phase accumulated in uniform bus leads from the additional phase
    # of the open coupling region. It does not alter the physical scattering matrix.
    excess=[]; transits=[]
    for row in rows:
        q=row['columns']['bus']; through=q['channels']['bus_right']
        s=np.asarray(through['re'])+1j*np.asarray(through['im'])
        phase=np.asarray(q['reference_beta_rad_um'])*q['reference_transit_length_um']
        excess.append(s*np.exp(-1j*phase));transits.append(np.exp(1j*phase))
    c=len(WAVES)//2
    result['straight_bus_deembedding']={
        'mesh_order':[20,24],'signed_convention':'phase of coarse times conjugate of fine',
        'center_wavelength_um':float(WAVES[c]),
        'center_excess_phase_rad':[float(np.angle(a[c])) for a in excess],
        'center_transit_shift_rad':float(paired(*transits)[c]),
        'center_excess_shift_rad':float(paired(*excess)[c]),
        'signed_excess_shift_rad_by_wavelength':vectors(paired(*excess))}
    return result


def analyze(root):
    runs=[]
    for vendor in ('lumerical','tidy3d'):
        for r in (20,24):
            columns={}; devinfo=None
            for launch in ('bus','leg'):
                ref=read(root,vendor,r,launch+'-reference',launch)
                dev=read(root,vendor,r,'coupler',launch)
                devinfo=dev[0]
                columns[launch]=column(ref,dev)
            runs.append(dict(vendor=vendor,resolution=r,wavelength_um=WAVES.tolist(),columns=columns,
                             geometry=devinfo['config']['geometry'],ports=devinfo['config']['ports'],
                             mirror_reciprocity=mirror_reciprocity(columns)))
    return dict(schema=1,protocol_sha256=file_sha(Path(__file__).resolve().parents[1]/'docs/verification/curved-ring-coupler-protocol.json'),
        gates=GATES,runs=runs,mesh_comparisons={vendor:mesh_comparison([k for k in runs if k['vendor']==vendor]) for vendor in ('lumerical','tidy3d')},
        scope='Two left-incident columns in an open semicircle/bus test fixture. Positive transverse E gauge at each axis-normal port. '
              'Source-normalized complex scattering at the measured terminal planes. Power is |S|²; missing power includes radiation, higher modes and numerical error. '
              'Current vendor loaded-ring observables do not measure this four-port fixture. No phase assigned to a weak or unsettled channel.')


def retry_needed(col,launch):
    # Exclude a low amplitude or phase floor as a reason to spend additional GPU time.
    own = col['channels'][launch+'_left']
    significant_unsettled_return = (own['appreciable_final_bins_failing_power_window']>0 or
                                    own['strong_bins_failing_window']>0)
    main_unsettled = any(col['channels'][p]['strong_bins_failing_window']>0 for p in ('bus_right','leg_right'))
    return significant_unsettled_return or main_unsettled


def initial_history_delta(first,second,stem):
    with np.load(first/(stem+'.npz'),allow_pickle=False) as a, np.load(second/(stem+'.npz'),allow_pickle=False) as b:
        t=a['time_um_c']; n=len(t); np.testing.assert_array_equal(b['time_um_c'][:n],t)
        traces=a['projections']; longer=b['projections'][:n]
        norm=float(np.linalg.norm(traces))
        if norm==0:raise ValueError(f'No overlapping signal for {stem}')
        relative_l2=float(np.linalg.norm(longer-traces)/norm)
        if not np.isfinite(relative_l2) or relative_l2>1e-5:
            raise ValueError(f'Doubled-stage overlapping history changed by {relative_l2:.3g} relative L2 for {stem}')
        return dict(bitwise_identical=bool(np.array_equal(traces,longer)), first_samples=n,
                    relative_l2=relative_l2, relative_l2_tolerance=1e-5)


def selected_duration_columns(root):
    for vendor in ('lumerical','tidy3d'):
        for resolution in (20,24):
            for launch in ('bus','leg'):
                roles=(launch+'-reference','coupler')
                nominal=column(*(read(root,vendor,resolution,role,launch) for role in roles))
                if retry_needed(nominal,launch):
                    yield vendor,resolution,launch,roles,nominal


def duration_analysis(root):
    result=[]
    longroot=root/'duration-x2'
    for vendor,r,launch,roles,nominal in selected_duration_columns(root):
        pair=[read(longroot,vendor,r,role,launch,2) for role in roles]
        longer=column(*pair)
        deltas={}
        for port,native in nominal['channels'].items():
            q=longer['channels'][port]
            before=np.array(native['re'])+1j*np.array(native['im'])
            after=np.array(q['re'])+1j*np.array(q['im'])
            j=len(WAVES)//2
            deltas[port]=dict(max_complex_delta=float(np.max(abs(after-before))),
                center_complex_delta=float(abs(after[j]-before[j])),
                center_power_delta=float(abs(after[j])**2-abs(before[j])**2),
                nominal_valid_power_bins=sum(native['power_valid']),extended_valid_power_bins=sum(q['power_valid']),
                nominal_valid_phase_bins=sum(native['phase_valid']),extended_valid_phase_bins=sum(q['phase_valid']))
        historical={role:initial_history_delta(root,longroot,f'{vendor}-r{r}-{role}-{launch}') for role in roles}
        result.append(dict(vendor=vendor,resolution=r,launch=launch,duration_um_c=pair[1][0]['config']['duration_um_c'],
                           full_duration_column=longer,nominal_to_doubled=deltas,overlapping_native_history=historical))
    return dict(schema=1,wavelength_um=WAVES.tolist(),runs=result,
                protocol_sha256=file_sha(Path(__file__).resolve().parents[1]/'docs/verification/curved-ring-coupler-duration-protocol.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--duration-check',action='store_true')
    mode.add_argument('--list-durations',action='store_true',help='List the registered paired stages that need twice the duration.')
    args=p.parse_args()
    if args.list_durations:
        if args.output: p.error('--list-durations prints the stage selection to stdout.')
        for vendor,r,launch,roles,_ in selected_duration_columns(args.input):
            for role in roles:
                print(vendor,r,role,launch)
    else:
        if args.output is None: p.error('Select an output path for the spectral receipt.')
        report=duration_analysis(args.input) if args.duration_check else analyze(args.input)
        with tempfile_file(args.output,'w') as out:
            json.dump(report,out,separators=(',',':'),allow_nan=False)
            out.write('\n')
