"""Extract guided waves and an independent signed closed contour from saved native E/H."""
import argparse
import json
from pathlib import Path
import numpy as np

from backend.adapters.fdtdx_ports3d_adapter import modal_amplitudes
from scripts.grating_xz_geometry import CASES,DX,PROTOCOL,WAVES,flat_cases,planes,settings
from scripts.grating_xz_gpu import file_sha

QUANTITIES=('T','R','up','down','left_net','right_net','imbalance')
PHASES=('t','r')


def face_power(v,face):
    """Input [window,freq,component,x,y,z]; full periodic y and trapezoidal x or z."""
    field=np.asarray(v,dtype=np.complex128)
    if face in ('left','right'):
        f=.5*np.real(field[:,:,1]*field[:,:,5].conj()-field[:,:,2]*field[:,:,4].conj())
        f=f[:,:,0,:,:].sum(axis=2)
    else:
        f=.5*np.real(field[:,:,0]*field[:,:,4].conj()-field[:,:,1]*field[:,:,3].conj())
        f=f[:,:,:,:,0].sum(axis=3)
    return (.5*(f[:,:,0]+f[:,:,-1])+f[:,:,1:-1].sum(axis=2))*DX**2


def load_stage(data,case,scale):
    key=f'{case}-t{scale}';jp=data/(key+'.json');npz=data/(key+'.npz')
    m=json.loads(jp.read_text())
    if m['raw_sha256']!=file_sha(npz) or m['sources'][PROTOCOL]!=file_sha(PROTOCOL):
        raise ValueError('Acquisition provenance mismatch: '+key)
    cfg=settings(case,scale);p=planes(cfg)
    if m['config']!=json.loads(json.dumps(cfg)):
        raise ValueError('Geometry or time configuration mismatch: '+key)
    flux={};amps={};uniform_y=[];other_pol=[]
    with np.load(npz) as raw:
        if not np.array_equal(WAVES,raw['wavelength_um']):raise ValueError('Frequency coordinate mismatch.')
        for face in ('left','right','top','bottom'):
            field=raw[face]
            flux[face]=face_power(field,face)
            profile=field[-1].astype(np.complex128)
            denom=np.linalg.norm(profile.reshape(len(WAVES),-1),axis=1)
            other_pol.append(np.linalg.norm(profile[:,[0,2,4]].reshape(len(WAVES),-1),axis=1)/np.maximum(denom,1e-300))
            noise=profile-profile.mean(axis=-2,keepdims=True)
            uniform_y.append(np.linalg.norm(noise.reshape(len(WAVES),-1),axis=1)/np.maximum(denom,1e-300))
            if face in ('left','right'):
                lo,hi=p['mode_local_z']
                amps[face]=np.array([modal_amplitudes(v[:,:,:,:,lo:hi],raw[face+'_mode_e'],raw[face+'_mode_h'],DX**2)[0]
                                     for v in field])
    return {'meta':m,'flux':flux,'amp':amps,'field_y':np.max(uniform_y,axis=0),'other_polarization':np.max(other_pol,axis=0),'key':key,
            'native_sha256':file_sha(jp)}


def observe(device,ridge,film):
    m=device['meta'];flat=m['config']['state']!='pattern'
    if flat:ridge=film=device
    inc=ridge['amp']['left'][:,:,0]
    p0=abs(inc)**2
    f={k:v/p0 for k,v in device['flux'].items()}
    t=device['amp']['right'][:,:,0]/inc
    minus=device['amp']['left'][:,:,1]
    if not flat:minus=minus-ridge['amp']['left'][:,:,1]
    r=minus/inc
    v={'T':abs(t)**2,'R':abs(r)**2,'up':f['top'],'down':-f['bottom'],
       'left_net':f['left'],'right_net':f['right'],
       'imbalance':f['left']-f['right']-f['top']+f['bottom'],'t':t,'r':r}
    power_window=np.max([abs(v[key][:-1]-v[key][-1]).max(axis=0)
                         for key in ('up','down','left_net','right_net','imbalance')],axis=0)
    complex_window=np.max([abs(v[key][:-1]-v[key][-1]).max(axis=0) for key in PHASES],axis=0)
    temporal_match=(m['time_windows']==ridge['meta']['time_windows'] and
                    m['config']['duration_um_c']==ridge['meta']['config']['duration_um_c'])
    port_matches=(temporal_match and m['ports']['left']['plane_sha256']==ridge['meta']['ports']['left']['plane_sha256'] and
                  m['ports']['right']['plane_sha256']==film['meta']['ports']['right']['plane_sha256'] and
                  m['source_material_sha256']==ridge['meta']['source_material_sha256'] and
                  m['source_profile_sha256']==ridge['meta']['source_profile_sha256'])
    checks={'identity':np.full(len(WAVES),port_matches),'spatial_TE':np.ones(len(WAVES),bool),
            'native_y_invariance':device['field_y']<=.001,'time_flux':power_window<=.02,
            'time_complex':complex_window<=.01,'late_norm':np.full(len(WAVES),m['residual_field_norm']<=1e-4),
            'flux_closed':abs(v['imbalance'][-1])<=.02}
    for port in m['ports'].values():
        checks['spatial_TE']&=((np.asarray(port['ey_fraction'])>=.99)&(port['y_variation']<=.001)&
                (abs(np.asarray(port['neff'])-port['independent_neff'])<=.02)&
                (np.asarray(port['z_edge_energy_fraction'])<=.02))
    if flat:
        checks['straight_power']=abs(v['T'][-1]-1)<=.02
        checks['straight_return']=abs(r[-1])<=.03
    else:
        for ref,label in ((ridge,'ridge'),(film,'film')):
            o=observe(ref,ref,ref)
            checks[label+'_reference']=o['valid']
    floor=np.maximum.reduce([np.full(len(WAVES),.03),
         3*abs(ridge['amp']['left'][-1,:,1]/ridge['amp']['left'][-1,:,0]),
         3*abs(r[:-1]-r[-1]).max(axis=0)])
    valid=np.logical_and.reduce(list(checks.values()))
    return {'windows':v,'checks':checks,'valid':valid,'r_phase':valid&(abs(r[-1])>floor),
            't_phase':valid&(abs(t[-1])>.03),'r_floor':floor,'time_flux_change':power_window,
            'time_complex_change':complex_window,'field_y':device['field_y']}


def flat_beta(flat):
    length=7.
    t=flat['amp']['right'][:,:,0]/flat['amp']['left'][:,:,0]
    prior=2*np.pi/WAVES*np.asarray(flat['meta']['ports']['left']['neff'])*length
    phase=np.angle(np.asarray(t,np.complex128))
    phase+=2*np.pi*np.rint((prior[None,:]-phase)/(2*np.pi))
    order=np.argsort(2*np.pi/WAVES)
    step=np.diff(phase[:,order],axis=1)
    smooth=np.all((step>0)&(step<np.pi),axis=1)
    valid=(phase>0)&(abs(phase-prior)<=np.pi/2)&smooth[:,None]
    return phase/length,valid


def interior_coefficients(row,ridge,film):
    br,mr=flat_beta(ridge);bf,mf=flat_beta(film)
    leads={'t':br+1.04*bf,'r':2*br}
    count=mr.all(axis=0)&mf.all(axis=0)
    info={'beta_ridge_rad_per_um':encode(br[-1]),'beta_film_rad_per_um':encode(bf[-1]),
          'all_window_branch_valid':encode(count)}
    for k in PHASES:
        coef=row['windows'][k]*np.exp(-1j*leads[k])
        valid=row[k+'_phase']&count
        info[k+'_removed_lead_phase_rad']=encode(leads[k][-1])
        info[k+'_coefficient_at_coupon_boundary']=encode(coef[-1])
        info[k+'_phase_valid']=encode(valid)
        row['windows']['interior_'+k]=coef
        row['interior_'+k+'_phase']=valid
    return info


def stage_refs(case):
    return flat_cases(settings(case)) if settings(case)['state']=='pattern' else (case,case)


def encode(v):
    a=np.asarray(v)
    if np.iscomplexobj(a):return np.stack([a.real,a.imag],axis=-1).tolist()
    return a.tolist()


def deltas(cases,key):
    names=('native','coarse-x','coarse-z','coarse-xz','shift-x','shift-z')
    base,cx,cz,both,shiftx,shiftz=[cases[n]['windows'][key][-1] for n in names]
    is_phase=key in (*PHASES,'interior_t','interior_r')
    def change(b,a):
        return np.angle(b*a.conj()) if is_phase else b-a
    x,z=change(cx,base),change(cz,base)
    interaction=change(both,base)-x-z
    if is_phase:interaction=np.angle(np.exp(1j*interaction))
    sx,sz=change(shiftx,cx),change(shiftz,cz)
    mask=np.logical_and.reduce([cases[n][key+'_phase' if is_phase else 'valid'] for n in names])
    mask &= cases['boundary_control'][key+'_phase' if is_phase else 'valid']
    minimum=.1 if is_phase else .01
    result=[]
    for i in range(len(WAVES)):
        if not mask[i]:label='unqualified'
        elif max(abs(x[i]),abs(z[i]))<=minimum:label='small'
        elif abs(x[i])>minimum and abs(x[i])>2*max(abs(z[i]),abs(interaction[i]),abs(sx[i])):label='x'
        elif abs(z[i])>minimum and abs(z[i])>2*max(abs(x[i]),abs(interaction[i]),abs(sz[i])):label='z'
        else:label='mixed'
        result.append(label)
    return {'x_effect':encode(x),'z_effect':encode(z),'xz_interaction':encode(interaction),
            'x_block_origin_delta':encode(sx),'z_block_origin_delta':encode(sz),'classification':result}


def summarize(data,out,spectra):
    history={};selected={};durations={}
    for case in CASES:
        d1=load_stage(data,case,1)
        history[d1['key']]=d1
        d2=(data/f'{case}-t2.json').exists()
        if d2:
            later=load_stage(data,case,2);history[later['key']]=later
        selected[case]=later if d2 else d1
        durations[case]=2 if d2 else 1
    versions={json.dumps(x['meta']['versions'],sort_keys=True) for x in history.values()}
    code={json.dumps(x['meta']['sources'],sort_keys=True) for x in history.values()}
    targets={(x['meta']['device_kind'],x['meta']['performance']['platform']) for x in history.values()}
    if len(versions)!=1 or len(code)!=1 or len(targets)!=1 or next(iter(targets))[1]!='gpu':
        raise ValueError('All coefficients require one solver, implementation and NVIDIA device family.')
    cases={}
    rows={}
    for case,stage in selected.items():
        ridge,film=stage_refs(case)
        ridge=(history[f'{ridge}-t{durations[case]}'] if stage['meta']['config']['state']=='pattern' else stage)
        film=selected[film]
        o=observe(stage,ridge,film)
        interior=interior_coefficients(o,ridge,film)
        cases[case]=o
        m=stage['meta']
        rows[case]={'selected':stage['key'],'ridge_reference':ridge['key'],
                    'film_reference':film['key'],'raw_sha256':m['raw_sha256'],
                    'failed_checks':{k:encode(~v) for k,v in o['checks'].items() if not v.all()},
                    'qualified':encode(o['valid']),'r_phase_valid':encode(o['r_phase']),
                    't_phase_valid':encode(o['t_phase']),'r_floor':encode(o['r_floor']),
                    'max_window_complex':encode(o['time_complex_change']),'max_window_flux':encode(o['time_flux_change']),
                    'joint_field_y_variation':encode(o['field_y']),'non_TE_joint_field_L2_fraction':encode(stage['other_polarization']),'residual_norm':m['residual_field_norm'],
                    'secondary_coupon_boundary':interior,
                    'silicon_area_um2_xyz_components':m['silicon_area_um2_per_unit_transverse_length_xyz_components'],
                    'ports':m['ports'],'final':{k:encode(q[-1]) for k,q in o['windows'].items()}}
    ref,larger=cases['native'],cases['native-wide']
    bmask=ref['valid']&larger['valid']
    bdelta={k:abs(ref['windows'][k][-1]-larger['windows'][k][-1]) for k in ('T','R','up','down','left_net','right_net')}
    bmask &= np.max(list(bdelta.values()),axis=0)<=.01
    scope={}
    for k in (*PHASES,'interior_t','interior_r'):
        d=abs(np.angle(ref['windows'][k][-1]*larger['windows'][k][-1].conj()))
        bdelta[k+'_phase_rad']=d
        scope[k+'_phase']=bmask&ref[k+'_phase']&larger[k+'_phase']&(d<=.05)
    cases['boundary_control']={**scope,'valid':bmask}
    ids=list(CASES)
    np.savez_compressed(spectra,case=ids,wavelength_um=WAVES,window_fraction=[.8,.9,1.],
        **{k:np.stack([cases[c]['windows'][k] for c in ids]) for k in (*QUANTITIES,*PHASES,'interior_t','interior_r')},
        valid=np.stack([cases[c]['valid'] for c in ids]),r_phase_valid=np.stack([cases[c]['r_phase'] for c in ids]),
        t_phase_valid=np.stack([cases[c]['t_phase'] for c in ids]),
        interior_t_phase_valid=np.stack([cases[c]['interior_t_phase'] for c in ids]),
        interior_r_phase_valid=np.stack([cases[c]['interior_r_phase'] for c in ids]))
    stages={}
    for id,s in history.items():
        m=s['meta'];p=m['performance']
        r,f=stage_refs(m['config']['case'])
        # Original matched references are retained even if the registered recovery replaced them.
        own_scale=2 if id.endswith('t2') else 1
        refs=[history.get(f'{c}-t{own_scale}',history[f'{c}-t1']) for c in (r,f)]
        a=observe(s,*refs)
        stages[id]={'receipt_sha256':s['native_sha256'],'raw_sha256':m['raw_sha256'],'sources':m['sources'],
            'versions':m['versions'],'device':m['device_kind'],'performance':p,'wall_s':m['wall_s'],'material_sha256':m['material_sha256'],
            'jax_allocator_byte_counters':m['jax_allocator_byte_counters'],'memory_scope':m['memory_scope'],
            'timing_scope':m['timing_scope'],
            'source_native_neff':m['source_native_neff'],'source_native_y_variation':m['source_native_y_variation'],
            'source_profile_sha256':m['source_profile_sha256'],'source_material_sha256':m['source_material_sha256'],
            'residual_field_norm':m['residual_field_norm'],'original_or_extended_mask':encode(a['valid']),
            'failed_checks':{k:encode(~v) for k,v in a['checks'].items() if not v.all()},'contour_um':m['contour_um'],
            'placed_boundaries':m['placed_boundaries']}
    if len({v['performance']['acquisition_id'] for v in stages.values()})!=len(stages):
        raise ValueError('Distinct CUDA acquisitions required.')
    receipt={'schema':1,'protocol_sha256':file_sha(PROTOCOL),'wavelength_um':WAVES.tolist(),'cases':rows,
        'outer_boundary':{'power_pass':encode(bmask),'phase_pass':{k:encode(v) for k,v in scope.items()},
                          'absolute_changes':{k:encode(v) for k,v in bdelta.items()}},
        'factorial':{k:deltas(cases,k) for k in ('T','R','up','down','t','r','interior_t','interior_r')},
        'secondary_reference_planes_protocol_sha256':file_sha('docs/verification/grating-xz-reference-planes-protocol.json'),'native_acquisitions':stages,
        'total_cuda_event_s':sum(row['performance']['cuda_event_elapsed_seconds'] for row in stages.values()),
        'total_native_wall_s':sum(row['wall_s'] for row in stages.values()),
        'portable_spectra':{'name':spectra.name,'sha256':file_sha(spectra),'bytes':spectra.stat().st_size,
            'array_axes':['case','time_window','wavelength_um'],'mask_axes':['case','wavelength_um']},
        'scope':'Local modal TE amplitudes at x=-1 and +6 um on a y-periodic eight-period coupon. Positive-exponent phasors with positive-Ey gauge. T is right outgoing power, R is coherent left return with matched ridge background subtraction. Whole-face up and down are outward, signed and include all propagating and near-field terms. Silicon area is preserved within the fixed Maxwell mesh. This measures local sensitivity to geometry representation. The public Tidy3D final fiber product contains different aperture, illumination and observable. Ansys uses a different focused grating stack.'}
    out.write_text(json.dumps(receipt,allow_nan=False,separators=(',',':'))+'\n')
    return receipt
