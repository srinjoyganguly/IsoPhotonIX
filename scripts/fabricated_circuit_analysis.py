"""Independent two-wave transfer calculation and direct full-wave comparisons at registered planes."""
from pathlib import Path
import math
import numpy as np
from qualify_fabricated_circuit import load,save,sha,PROTOCOL
from backend.compact_network import solve_circuit
from backend.project import normalize_project


def matrix(record):
    """Transport invalid complete rows as NaN locally, never as valid zero S."""
    values=np.full((len(record['valid_bin']),2,2),np.nan+1j*np.nan)
    for i,valid in enumerate(record['valid_bin']):
        if valid:
            values[i]=np.asarray(record['s_real'][i])+1j*np.asarray(record['s_imag'][i])
    return values


def series_transfer(matrices):
    """Eliminate right incident amplitude independently through two-wave chain matrices."""
    total=np.eye(2,dtype=complex)
    for s in matrices:
        if abs(s[1,0])<1e-12:
            raise ValueError('Forward transfer coefficient too small for independent chain method.')
        total=total@np.array([[1/s[1,0],-s[1,1]/s[1,0]],
            [s[0,0]/s[1,0],s[0,1]-s[0,0]*s[1,1]/s[1,0]]])
    a,b,c,d=total.ravel()
    return np.array([[c/a,(a*d-b*c)/a],[1/a,-b/a]])


def network(primitive,spacer,kind):
    route=['A','L','B'] if kind=='measured' else ['A','B']
    models={'gap':primitive}
    if 'L' in route:models['spacer']=spacer
    return {'schema':'isophotonix-circuit','schema_version':1,'models':models,
            'instances':[{'id':item,'model':'spacer' if item=='L' else 'gap'} for item in route],
            'connections':[{'a':[a,'p2'],'b':[b,'p1'],'length_um':2. if kind=='analytic' else 0.}
                           for a,b in zip(route,route[1:])],
            'external_ports':[{'name':'input','endpoint':['A','p1']},{'name':'output','endpoint':['B','p2']}]}


def interior_material(path,rail_bounds,study):
    """Independently inspect saved native dielectric volume away from interpolated interfaces."""
    with np.load(path,allow_pickle=False) as data:
        x=data['x_um'][None,None,:];y=data['y_um'][None,:,None];z=data['z_um'][:,None,None]
        epsilon=data['epsilon']
        half_y,half_z=study.core.size.y/2,study.core.size.z/2
        occupied=np.zeros(x.shape,dtype=bool);margin=1.5/study.resolution
        uniform_x=np.ones(x.shape,dtype=bool)
        for low,high in rail_bounds:
            occupied|=(x>=low)&(x<=high)
            uniform_x&=(abs(x-low)>margin)&(abs(x-high)>margin)
        uniform=uniform_x&(abs(abs(y)-half_y)>margin)&(abs(abs(z)-half_z)>margin)
        expected=np.where(occupied&(abs(y)<half_y)&(abs(z)<half_z),
                          study.core.refractive_index**2,study.cladding_index**2)
        error=float(abs(epsilon[uniform]-expected[uniform]).max())
        return {'source':'Meep interpolated epsilon on the final exported field grid','margin_from_each_physical_face_um':margin,
                'checked_voxels':int(uniform.sum()),'total_voxels':int(epsilon.size),'max_abs_epsilon_error':error,
                'inside_core_voxels':int((uniform&(expected>study.cladding_index**2)).sum())}


def spacer_phase(model):
    w=np.asarray(model['wavelength_um']);s=matrix(model)
    length=model['ports'][1]['reference_plane_um']-model['ports'][0]['reference_plane_um']
    beta=2*np.pi*np.asarray(model['ports'][1]['neff_real'])/w
    return [{'wavelength_um':float(w[i]),'direction':f'S{out+1}{inc+1}',
             'measured_through_power':float(abs(s[i,out,inc])**2),
             'native_minus_neff_phase_rad':float(np.angle(s[i,out,inc]*np.exp(-1j*beta[i]*length)))}
            for i in range(len(w)) if model['valid_bin'][i] for out,inc in ((1,0),(0,1))]


def differential_reference(state,resolution,models):
    """Diagnostic only: native straight-reference length ratio with no device scattering."""
    ref={}
    for name in ('short_pair','long_pair','spacer'):
        folder=state/name/f'r{resolution}'
        jobdir=state/'runs'/load(folder/'submitted.json')['job']
        with np.load(jobdir/'sparameters.npz',allow_pickle=False) as data:
            ref[name]=data['reference_through']
    mask=np.logical_and.reduce([models[k]['valid_bin'] for k in ref])
    rows=[]
    for i,wave in enumerate(models['spacer']['wavelength_um']):
        if not mask[i]:continue
        for direction,port_index in [('forward',0),('reverse',1)]:
            # The two vacuum-interruption reference solves each contain only continuous guide.
            long=ref['long_pair'][i,port_index];short=ref['short_pair'][i,port_index]
            if abs(short)<1e-8:continue
            delta_length=2.
            transfer=long/short
            neff=models['spacer']['ports'][port_index]['neff_real'][i]
            phase=float(np.angle(transfer*np.exp(-2j*np.pi*neff*delta_length/wave)))
            rows.append({'wavelength_um':wave,'direction':direction,'reference_span_difference_um':delta_length,
                'measured_transfer':[transfer.real,transfer.imag],'mpb_neff':neff,
                'measured_neff_branch_nearest_mpb':neff+phase*wave/(2*np.pi*delta_length),
                'relative_phase_vs_mpb_rad':phase,
                'relative_phase_vs_independent_two_um_guide_rad':float(np.angle(transfer*ref['spacer'][i,port_index].conjugate()))})
    return rows


def analyze(state,protocol,output):
    if not output:raise ValueError('Choose --receipt for the derived evaluation.')
    receipt={'schema':'isophotonix-fabricated-circuit-qualification-result','schema_version':1,
             'registered_protocol_sha256':sha(PROTOCOL),'source_freeze_manifest_sha256':sha(state/'runtime-source.json'),
             'negative_mask_control':load(state/'negative-spacing/blocked.json'),'native_cases':[],
             'comparisons':{},'mesh_residual_changes':{},'measured_spacer_vs_modal_index':{},'supplemental_differential_straight_reference':{},'passed_all_primary_gates':True}
    residuals={}
    for r in protocol['native']['meshes']:
        models={}
        for key in protocol['devices']:
            folder=state/key/f'r{r}'; marker=load(folder/'submitted.json')
            if marker['protocol_sha256']!=sha(PROTOCOL):raise ValueError('Native case registration differs.')
            jobdir=state/'runs'/marker['job']
            model=load(folder/'compact-model.json');models[key]=model
            doc=load(folder/'project.json');cfg=normalize_project(doc).compile();geom=load(folder/'mask-report.json')
            meta=load(jobdir/'metadata.json');job=load(jobdir/'job.json')
            gates=protocol['comparison'];mask=np.array(model['valid_bin'])
            s=matrix(model)[mask]
            maxsv=float(np.linalg.svd(s,compute_uv=False)[:,0].max()) if len(s) else None
            reciprocity=float(abs(s[:,0,1]-s[:,1,0]).max()) if len(s) else None
            ok=bool(mask.all() and maxsv<=gates['maximum_direct_singular_value'] and reciprocity<=gates['maximum_native_reciprocity_absolute'])
            settlement={stage:{k:meas[k] for k in ['settled','energy_ratio','spectral_relative_change','time_steps','elapsed_fs','total_seconds']} for stage,meas in meta['settlement'].items() if stage in protocol['native']['stages']}
            assert len(settlement)==4
            ok=ok and all(row['settled'] for row in settlement.values())
            assert geom['project_sha256']==sha(jobdir/'project.json') and sha(folder.parent/'design.gds')==geom['drc']['gds_sha256']
            assert all(abs(p['reference_plane_um']-wanted)<1e-9 for p,wanted in zip(model['ports'],protocol['devices'][key]['ports_x_um'],strict=True))
            receipt['native_cases'].append(dict(device=key,mesh=r,actual_target=meta['actual_device'],versions=meta['versions'],
                job=job['id'],project_sha256=geom['project_sha256'],native_config_sha256=geom['native_config_sha256'],
                geometry_xor_area_um2=geom['gds_import']['geometry_xor_area_um2'],gds_sha256=geom['drc']['gds_sha256'],
                process_sha256=geom['drc']['process_sha256'],rules_sha256=geom['drc']['rules_sha256'],
                drc_engine=geom['drc']['engine'],drc_version=geom['drc']['version'],drc_status=geom['drc']['status'],
                mask_area_um2=geom['drc']['layers'][0]['mask_area_um2'],rail_bounds_um=geom['rail_bounds_um'],
                ports_um=[p['reference_plane_um'] for p in model['ports']],measured_grid_xyz=list(reversed(meta['field_shape'])),
                cells=math.prod(meta['field_shape']),worker_seconds=meta['total_seconds'],settlement=settlement,
                hashes={k:sha(jobdir/k) for k in ('implementation.zip','arrays.npz','sparameters.npz','reference-forward-monitors.npz','device-forward-monitors.npz','reference-reverse-monitors.npz','device-reverse-monitors.npz')},
                native_wavelength_um=model['wavelength_um'],valid_bins=model['valid_bin'],
                process_wall_seconds=job['elapsed_s'],native_config_file_sha256=sha(jobdir/'config.json'),
                supplemental_native_dielectric=interior_material(jobdir/'arrays.npz',geom['rail_bounds_um'],cfg),
                guided_checks=meta['modal_checks'],maximum_singular_value=maxsv,reciprocity_abs_max=reciprocity,passed=ok))
            receipt['passed_all_primary_gates'] &=ok
        receipt['supplemental_differential_straight_reference'][str(r)]=differential_reference(state,r,models)
        receipt['measured_spacer_vs_modal_index'][str(r)]=spacer_phase(models['spacer'])
        for kind,target in [('zero','short_pair'),('measured','long_pair'),('analytic','long_pair')]:
            net=network(models['primitive'],models['spacer'],kind);result=solve_circuit(net)
            save(state/f'network-{kind}-r{r}.json',net);save(state/f'result-{kind}-r{r}.json',result)
            from isophotonix.circuit import compare_direct
            comparison=compare_direct(net,models[target],power_tolerance=gates['maximum_absolute_power_difference'],
                complex_tolerance=gates['maximum_complex_modulus_difference'],phase_tolerance_rad=gates['maximum_wrapped_phase_difference_rad'],
                weak_power_threshold=gates['phase_cutoff_both_powers_greater_than'],weak_complex_tolerance=gates['maximum_weak_complex_difference'])
            residual=matrix(result)-matrix(models[target])
            wave=result['wavelength_um'];p,d=matrix(models['primitive']),matrix(models['spacer']);computed=matrix(result)
            check=[]
            for i in range(len(wave)):
                if not result['valid_bin'][i]:continue
                sequence=[p[i]]
                if kind=='measured':sequence.append(d[i])
                if kind=='analytic':
                    n=models['primitive']['ports'][1]; beta=2*np.pi*(n['neff_real'][i]+1j*n['neff_imag'][i])/wave[i]
                    q=np.exp(1j*beta*2.);sequence.append([[0.,q],[q,0.]])
                sequence.append(p[i])
                independent=series_transfer([np.asarray(s) for s in sequence])
                check.append(float(np.max(abs(computed[i]-independent))))
            comparison['independent_transfer_max_abs']=max(check,default=None)
            comparison['numerical_method_valid']=bool(check) and max(check)<=gates['independent_multiple_reflection_network_maximum']
            comparison['reference_case']=target
            comparison['passed_all']=comparison['numerical_method_valid'] and comparison['qualification_counts']['pass']==4*len(wave)
            receipt['comparisons'][f'{kind}-r{r}']=comparison
            if kind!='analytic':receipt['passed_all_primary_gates'] &=comparison['passed_all']
            residuals[r,kind]=residual
    for kind in ('zero','measured','analytic'):
        a,b=protocol['native']['meshes']
        delta=abs(residuals[a,kind]-residuals[b,kind]);ok=np.isfinite(delta)
        peak=float(delta[ok].max()) if ok.any() else None
        entry={'valid_channel_samples':int(ok.sum()),'maximum_complex_residual_change':peak,
               'passed':bool(ok.all() and peak<=gates['maximum_complex_residual_change_across_meshes'])}
        receipt['mesh_residual_changes'][kind]=entry
        if kind!='analytic':receipt['passed_all_primary_gates'] &=entry['passed']
    save(output,receipt)
