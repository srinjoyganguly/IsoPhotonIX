"""Signed power forms and three-plane tests for finite-aperture ring circulation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_direction import FRACTIONS,ORDER,PLANES,PROTOCOL,SIDES,WAVELENGTHS,configuration
from scripts.loaded_ring_x_registration import digest,key,read
from scripts.qualify_loaded_ring_poles import finite_json

DX=.05
ANALYSIS_PROTOCOL='docs/verification/loaded-ring-direction-analysis-protocol.json'


def power_form(a,b,dx=DX):
    """Linear in a, conjugate-linear in b. Arrays are [Ex, Ez, Hx, Hz, ...] per plane."""
    forward=a[1]*b[2].conj()-a[0]*b[3].conj()
    adjoint=b[1].conj()*a[2]-b[0].conj()*a[3]
    return .25*dx**2*np.sum(forward+adjoint)


def norm_flux(a):
    return float(power_form(a,a).real)


def group_error(a,b):
    """Treat electric and magnetic spatial residuals equally despite different impedances."""
    values=[]
    for band in (slice(0,2),slice(2,4)):
        denominator=np.linalg.norm(a[band])
        if denominator<=1e-30:return float('inf')
        values.append((np.linalg.norm(a[band]-b[band])/denominator)**2)
    return float(np.sqrt(np.mean(values)))


def direction_result(device,forward,reverse):
    # All three native planes in each reference use one phase/power normalization.
    signed=[norm_flux(forward[1]),norm_flux(reverse[1])]
    if signed[0]<=0 or signed[1]>=0:return {'usable':False,'reason':'incorrect_reference_signed_flux','signed_reference':signed}
    basis=np.stack([forward/np.sqrt(signed[0]),reverse/np.sqrt(-signed[1])])
    coefs=[];conditions=[];overlaps=[]
    for i in (0,2,1):
        b=basis[:,i]
        gram=np.array([[power_form(w,v) for w in b] for v in b])
        if not np.allclose(gram,gram.T.conj(),rtol=1e-12,atol=1e-12):
            raise ValueError('Non-Hermitian reciprocity power form.')
        condition=float(np.linalg.cond(gram));conditions.append(condition)
        if not np.isfinite(condition) or condition>1e8:return {'usable':False,'reason':'singular_direction_basis'}
        overlaps.append(abs(gram[0,1])/np.sqrt(abs(gram[0,0]*gram[1,1])))
        coefs.append(np.linalg.solve(gram,np.array([power_form(device[i],v) for v in b])))
    fitted=np.mean(coefs[:2],axis=0)
    reconstructed=np.einsum('i,ipxz->pxz',fitted,basis[:,1])
    powers=abs(fitted)**2
    if powers.sum()<1e-30:return {'usable':False,'reason':'unresolved_interior_power'}
    net=norm_flux(device[1]);recon=norm_flux(reconstructed)
    return dict(usable=True,coefficients_real_imag=np.stack([fitted.real,fitted.imag],axis=1),
                plane_coefficient_relative_range=np.max(abs(coefs[:2]-fitted),axis=0)/np.maximum(np.abs(fitted),1e-30),
                power_plus_minus=powers,minus_fraction=powers[1]/powers.sum(),
                poynting_net=net,poynting_reconstructed=recon,coherent_interference=recon-(powers[0]-powers[1]),
                heldout_field_error=group_error(device[1],reconstructed),
                relative_signed_flux_error=abs(net-recon)/powers.sum(),gram_condition=max(conditions),
                gram_cross_overlap=float(max(overlaps)),direct_heldout_powers=abs(coefs[-1])**2)


def modes(data,waves):
    times=data['time_um_c'];values=data['projections'];dt=times[1]-times[0]
    basis=data.get('basis_wavelengths_um',data.get('projection_wavelengths_um',np.array([1.49,1.52,1.55,1.58,1.61])))
    if waves.min()<min(basis) or waves.max()>max(basis):raise ValueError('Mode extrapolation is not registered.')
    i=np.clip(np.searchsorted(basis,waves,side='right')-1,0,len(basis)-2)
    f=(waves-basis[i])/(basis[i+1]-basis[i]);result=[]
    for window in FRACTIONS:
        n=int(len(times)*window);blocks=[]
        for start in range(0,len(waves),32):
            sl=slice(start,min(start+32,len(waves)));w=waves[sl]
            q=(np.exp(2j*np.pi*times[None,:n]/w[:,None])@values[:n].reshape(n,-1))*dt
            q=q.reshape(len(w),*values.shape[1:]);ix=np.arange(len(w));weight=f[sl,None,None]
            blocks.append((1-weight)*q[ix,:,i[sl]]+weight*q[ix,:,i[sl]+1])
        result.append(np.concatenate(blocks))
    return np.array(result)


def external_ports(meta,a):
    cfg=meta['config'];drive=int(cfg['ports'][0]['inward_sign']<0)
    out=int(cfg['ports'][1]['inward_sign']>0)
    x=modes(a,WAVELENGTHS)
    incident=x[:,:,0,drive]
    wb=np.linspace(1.5,1.6,201)
    broad=modes(a,wb)[-1,:,0,drive]
    return dict(inc=incident,back=abs(x[:,:,0,1-drive]/incident)**2,through=abs(x[:,:,1,out]/incident)**2,
                incident_fraction=abs(incident)/max(abs(broad)))


def axial_index(field,wavelength,sign):
    # The same local coordinate and polarization gauge at all three equally spaced samples.
    # Ez-point Ex and Ez determine the relative electric phase independently of the magnetic readout.
    overlaps=np.array([np.vdot(a[:2],b[:2]) for a,b in zip(field[:-1],field[1:])])
    theta=sign*np.angle(overlaps)
    dk=2*np.pi/wavelength*np.diff(PLANES)
    bounds=(1.44,3.48)
    possible=(theta[None,:]+2*np.pi*np.arange(-2,3)[:,None])/dk
    valid=(possible>bounds[0])&(possible<bounds[1])&(abs(overlaps)[None,:]>0)
    return np.where(valid.sum(axis=0)==1,np.where(valid,possible,0.).sum(axis=0),np.nan)


def regions(a,side,crop,window,wi):
    if side not in a['sides']:side='east' # verified translation of the straight reference only
    i=a['sides'].index(side)*3
    cut=slice(crop,-crop) if crop else slice(None)
    return a['surface_EH_y'][window,wi,i:i+3,:,cut,cut]


def healthy(result):
    return bool(result.get('usable') and result['heldout_field_error']<=.15 and
                result['relative_signed_flux_error']<=.05 and result['gram_condition']<=3 and result['gram_cross_overlap']<=.20)


def stage_data(data):
    all_data={};identities={};timing={};implementations=set()
    for role in ORDER:
        mp=data/(role+'.json');npz=data/(role+'.npz');res=data/(role+'-resource.json')
        m=json.loads(mp.read_bytes());r=json.loads(res.read_bytes())
        if m['config']!=configuration(role) or digest(npz)!=m['arrays_sha256'] or r['stage_sha256']!=digest(mp):
            raise ValueError('Stage geometry, raw data, or resource receipt differs: '+role)
        implementations.add(json.dumps([m['sources'],m['versions'],r['versions'],r['python'],m['device_name'],r['geometry_certificate_sha256']],sort_keys=True))
        if m['performance']['platform']!='gpu' or 'NVIDIA' not in m['device_name']:
            raise ValueError('Expected native NVIDIA CUDA execution for '+role)
        with np.load(npz,allow_pickle=False) as f:a=dict(f)
        count=len(a['time_um_c'])
        if (not np.array_equal(a['surface_wavelength_um'],WAVELENGTHS) or not np.array_equal(a['surface_window_fraction'],FRACTIONS)
            or not np.array_equal(a['surface_time_cut_indices'],(FRACTIONS*count).astype(int))
            or a['surface_component'].tolist()!=['Ex','Ez','Hx','Hz'] or not np.isfinite(a['surface_EH_y']).all()):
            raise ValueError('Invalid signed-field channels or sampling windows for '+role)
        a['sides']=m['config']['observer_sides']
        a['external']=external_ports(m,a) if role!='ring' else {}
        all_data[role]=(m,a)
        ids={'stage':digest(mp),'field':m['arrays_sha256'],'resource':digest(res),'material':m['material_sha256']}
        traces=[]
        for path in sorted(data.glob(role+'*.telemetry.json')):
            info=json.loads(path.read_bytes())
            if info['returncode']==0 and info.get('stage_sha256')==ids['stage']:traces.append((path,info))
        if traces:
            trace_path,trace=max(traces,key=lambda item:len(item[1]['samples']))
            ids['sampled_hardware']=digest(trace_path)
        else:
            trace={'fields':[],'samples':[],'errors':['No completed board-sampling record matches this native receipt.']}
        sample_summary={}
        for i,name in enumerate(trace['fields'][1:],1):
            x=[row[i] for row in trace['samples'] if row[i] is not None]
            sample_summary[name]=[min(x),max(x)] if x else None
        identities[role]=ids
        perf=m['performance']
        timing[role]={'id':perf['acquisition_id'],'cuda_s':perf['cuda_event_elapsed_seconds'],
             'wall_s':m['wall_s'],'cells':perf['cells'],'steps':perf['steps'],'device':perf['device_kind'],
             'grid_shape':perf['grid_shape'],'spacing_um':perf['spacing_um'],'dt_seconds':perf['dt_seconds'],
             'simulated_duration_fs':perf['simulated_time_fs'],'compilation_s':perf['compile_seconds'],
             'synchronized_stepping_s':perf['synchronized_step_seconds'],'step_batches':perf['step_batches'],
             'million_cell_steps_per_elapsed_CUDA_s':perf['cells']*perf['steps']/(1e6*perf['cuda_event_elapsed_seconds']),
             'million_cell_steps_per_synchronized_s':perf['million_cell_steps_per_second'],
             'kernel_active_s':perf['kernel_active_seconds'],'kernel_timing_note':perf['kernel_timing_note'],
             'pre_run_MiB':r['pre_run_MiB'],'post_run_MiB':r['post_run_MiB'],'sampled_board_ranges':sample_summary,
             'hardware_samples':len(trace['samples']),'telemetry_errors':trace['errors']}
    if len(implementations)!=1:raise ValueError('Mixed numerical implementations, devices or installations.')
    if len({v['id'] for v in timing.values()})!=len(ORDER):raise ValueError('A native acquisition ID is duplicated.')
    return all_data,identities,timing


def baseline_check(data,baseline):
    from scripts.loaded_ring_x_spectra import native,extract,straight,WAVES
    m,a=data['ring']
    old,dpath=read(baseline,key(20,'zero'));_,rpath=read(baseline,key(20,'bottom-reference'))
    source=dict(E='source_E',H='source_H',time_offset_E='source_offset_E',time_offset_H='source_offset_H')
    if not all(m['source_waveform'][k]==old['source_and_offsets_sha256'][v] for k,v in source.items()):
        raise ValueError('Observer run changed the native driving fields or Yee time offsets.')
    if m['material_sha256']!=old['native']['material_sha256']:raise ValueError('Observed ring material differs from original.')
    with np.load(rpath,allow_pickle=False) as ar:ref=modes(ar,WAVELENGTHS)
    with np.load(dpath,allow_pickle=False) as ar:
        same_times=np.array_equal(a['time_um_c'],ar['time_um_c'])
        max_native_trace_difference=float(np.max(abs(a['projections']-ar['projections'])))
        old_signal=modes(ar,WAVELENGTHS)
    if not same_times or m['performance']['steps']!=old['native']['performance']['steps']:
        raise ValueError('Observer changed native steps or sample times.')
    inc=ref[:,:,0,0]
    def S(t):
        v=np.stack((t[:,:,0,1]-ref[:,:,0,1],t[:,:,1,0],t[:,:,2,1],t[:,:,3,0]),axis=-1)
        return v/inc[:,:,None]
    new,old_s=S(modes(a,WAVELENGTHS)),S(old_signal)
    original=extract(native(baseline,20,'zero'),straight(native(baseline,20,'bottom-reference')),straight(native(baseline,20,'top-reference')))
    phase_mask=original['phase_valid'][np.argmin(abs(WAVES[:,None]-WAVELENGTHS[None,:]),axis=0)]
    dp=float(np.max(abs(abs(new)**2-abs(old_s)**2)))
    dphase=float(np.max(abs(np.angle(new*old_s.conj())[:,phase_mask])))
    return dict(material_equal=True,source_and_offsets_equal=True,sample_times_equal=True,
                unchanged_geometry_run=dict(acquisition_id=old['native']['performance']['acquisition_id'],
                    native_acquisition_receipt_sha256=digest(dpath.with_suffix('.json')),
                    cuda_s=old['native']['performance']['cuda_event_elapsed_seconds'],
                    observed_ring_over_unobserved_cuda_s_ratio=m['performance']['cuda_event_elapsed_seconds']/old['native']['performance']['cuda_event_elapsed_seconds'],
                    caveat='Elapsed CUDA events include the native stepping batches. Run-to-run clock and temperature can vary. This paired timing ratio cannot isolate observer overhead.'),
                native_temporal_projection_max_absolute_change=max_native_trace_difference,
                max_external_power_difference=dp,max_resolved_external_phase_difference_rad=dphase,
                qualified=dp<=.002 and dphase<=.02),inc


def native_control(role,fields,wi,wv,crop):
    m,a=fields[role];sgn=1 if role.endswith('plus') else -1
    side=a['sides'][0];ext=a['external'];indices=[];signed=[]
    for window in range(3):
        surface=regions(a,side,crop,window,wi)
        indices.extend(axial_index(surface,wv,sgn));signed.extend(sgn*norm_flux(x)/abs(ext['inc'][window,wi])**2 for x in surface)
    ret=ext['back'][:,wi];t=ext['through'][:,wi];ii=ext['incident_fraction'][:,wi]
    q=m['config']['geometry']['case'].startswith('straight')
    checks=dict(index=bool(np.isfinite(indices).all() and min(indices)>1.44 and max(indices)<3.48),direction=bool(min(signed)>0),
          incident=bool(min(ii)>.03),return_power=bool(max(ret)<=(.0025 if q else .02)),transfer=bool(min(t)>=.80 and max(t)<=1.05))
    flux_error=np.max(abs(np.asarray(signed).reshape(3,3)-(1-ret)[:,None]))
    if q:checks['absolute_flux_normalization']=bool(flux_error<=.05)
    finite_indices=np.asarray(indices)[np.isfinite(indices)]
    index_range=[finite_indices.min(),finite_indices.max()] if finite_indices.size else [None,None]
    return dict(gates=checks,qualified=all(checks.values()),straight_guided_net_flux_error=float(flux_error) if q else None,
                axial_signed_index_range=index_range,axial_index_windows_and_intervals=np.asarray(indices).reshape(3,2),
                signed_flux_windows_and_planes=np.asarray(signed).reshape(3,3),unresolved_axial_phase_samples=int(6-finite_indices.size),
                signed_flux_over_incident_range=[min(signed),max(signed)],max_return_power=max(ret),
                guided_transfer_range=[min(t),max(t)],min_incident_fraction=min(ii))


def evaluate(data,baseline,outdir,receipt):
    fields,identities,timing=stage_data(data)
    exterior,inc=baseline_check(fields,baseline)
    details={};small=[];control_rows={role:[] for role in ORDER[:-1]}
    for wi,wv in enumerate(WAVELENGTHS):
        controls={};sides={}
        for crop in (0,4):
            for role in ORDER[:-1]:controls[role,crop]=native_control(role,fields,wi,wv,crop)
        for role in ORDER[:-1]:
            rows=[controls[role,c] for c in (0,4)]
            control_rows[role].append({'wavelength_nm':1000*wv,'failed':sorted({k for row in rows for k,v in row['gates'].items() if not v}),
                'max_return_power':max(row['max_return_power'] for row in rows),
                'full_aperture':rows[0] if wi==3 else None})
        for side in SIDES:
            reverse_index=1 if side=='east' else 0
            cases={}
            for crop in (0,4):
                nulls=[]
                for window in range(3):
                    rs=[regions(fields[k][1],side,crop,window,wi) for k in ('straight-plus','straight-minus')]
                    rb=[regions(fields[side+'-'+d][1],side,crop,window,wi) for d in ('plus','minus')]
                    interior=regions(fields['ring'][1],side,crop,window,wi)/inc[window,wi]
                    derived={n:direction_result(interior,*bases) for n,bases in [('straight',rs),('bend',rb)]}
                    calibration=[direction_result(trace,*rs) for trace in rb]
                    for idx,observed in enumerate(calibration):
                        if observed['usable']:
                            p=observed['power_plus_minus'];nulls.append(p[1-idx]/p.sum())
                        else:nulls.append(1.)
                    cases[crop,window]=(derived,calibration)
                # A local reflection in the reference device can masquerade as a circulating wave.
                # Include its independently measured external return as an additional conservative floor.
                for role in ('straight-plus','straight-minus',side+'-plus',side+'-minus'):nulls.append(controls[role,crop]['max_return_power'])
                cases[crop,'floor']=max(nulls)
            primary=cases[0,2][0]
            fraction=lambda r:float(r['power_plus_minus'][reverse_index]/np.sum(r['power_plus_minus'])) if r['usable'] else None
            vals={n:[fraction(cases[c,w][0][n]) for c in (0,4) for w in range(3)] for n in ('straight','bend')}
            floors=[cases[c,'floor'] for c in (0,4)]
            gates={'external_replay':exterior['qualified'],
                   'all_native_directions':all(controls[role,c]['qualified'] for c in (0,4) for role in ('straight-plus','straight-minus',side+'-plus',side+'-minus')),
                   'heldout_bent_basis':all(healthy(cases[c,w][0]['bend']) for c in (0,4) for w in range(3)),
                   'heldout_straight_basis':all(healthy(cases[c,w][0]['straight']) for c in (0,4) for w in range(3)),
                   'independent_curved_reference_nulls_qualified':all(healthy(null) for c in (0,4) for w in range(3) for null in cases[c,w][1])}
            if all(x is not None for vs in vals.values() for x in vs):
                gates['window_and_aperture_stability']=all(np.ptp(v)<=.02 for v in vals.values())
                gates['straight_and_bent_direction_share_agree']=max(abs(a-b) for a,b in zip(vals['bend'],vals['straight']))<=.03
                gates['counter_above_all_nulls']=min(vals['bend'])>max(.02,9*max(floors))
            else:gates['finite_counter_shares']=False
            sides[side]={'gates':gates,'qualified':all(gates.values()),'max_control_reverse_or_impurity':max(floors),
                'counter_fraction_bent':fraction(primary['bend']),'counter_fraction_straight':fraction(primary['straight']),
                'direct_signed_flux_over_incident':norm_flux(regions(fields['ring'][1],side,0,2,wi)[1])/abs(inc[2,wi])**2,
                'worst_bent_reference_null_heldout_RMS':max((r.get('heldout_field_error',float('inf')) for c in (0,4) for w in range(3) for r in cases[c,w][1])),
                'heldout_RMS_bent':primary['bend'].get('heldout_field_error'),'heldout_RMS_straight':primary['straight'].get('heldout_field_error'),
                'relative_signed_flux_error_bent':primary['bend'].get('relative_signed_flux_error'),
                'modal_plus_minus_over_incident':primary['bend'].get('power_plus_minus'),
                'bend_fraction_window_and_aperture':vals['bend']}
            details[f'{wv:.12f}-{side}']={'controls':{str(k):v for k,v in controls.items()},
                   'per_window_and_aperture':{str(k):v for k,v in cases.items()}}
        small.append({'wavelength_nm':1000*wv,'sides':sides,'both_sides_qualified':all(v['qualified'] for v in sides.values())})
    raw=outdir/'directional-analysis.json'
    raw.write_text(json.dumps(finite_json(details),separators=(',',':'),allow_nan=False)+'\n')
    pub=dict(protocol_sha256=digest(PROTOCOL),analysis_protocol_sha256=digest(ANALYSIS_PROTOCOL),source_sha256=digest(__file__),acquisitions=identities,timing=timing,
             total_CUDA_event_s=sum(v['cuda_s'] for v in timing.values()),total_native_wall_s=sum(v['wall_s'] for v in timing.values()),
             external_replay=exterior,observations=small,individually_driven_reference_controls=control_rows,
             frozen_numerical_source=dict(name='registered-numerics.zip',bytes=(data/'registered-numerics.zip').stat().st_size,sha256=digest(data/'registered-numerics.zip')),
             full_diagnostics=dict(name=raw.name,sha256=digest(raw),bytes=raw.stat().st_size),
             physical_scope='Signed cross-section flux and projection onto six physically driven finite reference states. A failed null, curvature dependence, or held-out spatial error prevents a unique directional attribution. Static dielectric absorption and intrinsic backscatter are not identified. The official Ansys data expose external ports, not internal directional fields.',
             interpolation_source='https://github.com/ymahlau/fdtdx/blob/v0.6.2/src/fdtdx/core/physics/curl.py#L9-L48',
             frequency_domain_flux_definition='https://fdtdx.readthedocs.io/en/latest/api/fdtdx.PhasorPoyntingFluxDetector.html')
    receipt.write_text(json.dumps(finite_json(pub),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ('data','baseline','outdir','receipt'):cli.add_argument('--'+field,required=True,type=Path)
    a=cli.parse_args();evaluate(a.data,a.baseline,a.outdir,a.receipt)
