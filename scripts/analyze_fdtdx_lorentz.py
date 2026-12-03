"""Reconstruct the local dispersion, staggered probe and normalized finite-device response independently."""
import argparse
from pathlib import Path
import numpy as np
from qualify_fabricated_circuit import ROOT,load,save,sha
from qualify_fdtdx_lorentz import DIGEST,PROTOCOL,case_config

C=.299792458


def harmonic(times,values,w):
    design=np.column_stack([np.cos(w*times),np.sin(w*times),np.ones(len(times))])
    coeff=np.linalg.lstsq(design,values,rcond=None)[0];z=complex(*coeff[:2])
    residual=float(np.linalg.norm(design@coeff-values)/max(np.linalg.norm(values-values.mean()),1e-30))
    return z,residual


def late(times,values,wavelength,duration):
    period=wavelength/C;omega=2*np.pi/period
    fit=[];res=[];counts=[]
    for low,high in [(duration-4*period,duration-2*period),(duration-2*period,duration)]:
        mask=(times>=low)&(times<high);z,error=harmonic(times[mask],values[mask],omega)
        fit.append(z);res.append(error);counts.append(int(mask.sum()))
    drift=float(abs(fit[1]-fit[0])/max(abs(fit[1]),1e-30))
    valid=bool(min(counts)>=16 and min(map(abs,fit))>1e-7*np.max(abs(values)) and drift<=.05 and max(res)<=.08)
    return {'phasor_re_im':[[p.real,p.imag] for p in fit],'drift':drift,'relative_fit_residual':res,'samples':counts,'qualified':valid}


def constitutive(mat,coefficients,dt_fs):
    records=[];worst=0.;worst_center=0.
    for wl in (1.48,1.55,1.62):
        period=wl/C;w=2*np.pi/period;step_phase=w*dt_fs
        physical=0j;discrete=0j;trajectory=np.zeros(int(np.ceil(150*period/dt_fs)))
        time=np.arange(len(trajectory))*dt_fs;forcing=np.cos(w*time)
        for pole,(a,b,c) in zip(mat['poles'],coefficients[:len(mat['poles'])],strict=True):
            z=np.exp(-1j*step_phase);discrete+=c/(z-a-b/z)
            f=1/wl;f0=pole['resonance_per_um'];physical+=pole['delta_epsilon']*f0**2/(f0**2-f**2-1j*pole['gamma_per_um']*f)
            previous=current=0.
            for j in range(len(trajectory)-1):
                after=a*current+b*previous+c*forcing[j];previous,current=current,after;trajectory[j+1]+=after
        used=time>=time[-1]-4*period;measured,fit_res=harmonic(time[used],trajectory[used],w)
        diff=float(abs(measured-discrete)/max(abs(discrete),1e-10));cont=float(abs(measured-physical)/max(abs(physical),1e-10))
        worst=max(diff,worst)
        if wl==1.55:worst_center=cont
        records.append({'wavelength_um':wl,'native_driven_chi':[measured.real,measured.imag],'direct_discrete_chi':[discrete.real,discrete.imag],
            'continuous_chi':[physical.real,physical.imag],'relative_discrete_error':diff,'relative_continuum_error':cont,'fit_residual':fit_res})
    return {'frequencies':records,'qualified':bool(worst<=.003 and worst_center<=.025 and all(q['native_driven_chi'][1]>0 for q in records))}


def find(state,solver,device,n,d,role,source_control=None):
    case=f'{solver}-{device}-r{n}-{d}fs-{role}'+('-common-source' if source_control=='common' else '')
    marker=state/(case+'.json');root=state
    if not marker.exists() and solver=='meep' and d==45:
        root=ROOT/'datasets/causal-layout-qualification/final';marker=root/(('guide' if role=='full' else 'weak')+f'-r{n}.json')
    if not marker.exists():raise FileNotFoundError(case)
    job=load(marker)['job'];folder=root/'runs'/job
    m=load(folder/'metadata.json');cfg=m['config'];assert cfg==case_config(solver,device,n,d,role=='weak',source_control)
    return folder,m


def raw_probe(a,pos,n):
    # Reconstruct from native raw output at staggered Ex/Ey/Ez physical sites. Axes are [z,y,x] in the archived field.
    out=[]
    for component,offset in enumerate(np.eye(3)/(2*n)):
        ids=[];frac=[]
        for j,key in enumerate('xyz'):
            axis=a['raw_'+key+'_um']+offset[j];lo=np.searchsorted(axis,pos[key],side='right')-1
            ids.append(int(lo));frac.append((pos[key]-axis[lo])/(axis[lo+1]-axis[lo]))
        block=a['raw_fields'][component,ids[2]:ids[2]+2,ids[1]:ids[1]+2,ids[0]:ids[0]+2]
        weights=[[1-v,v] for v in frac]
        out.append(float(np.einsum('zyx,z,y,x->',block,*weights[::-1])))
    return np.array(out)


def fdtdx_checks(a,m,n):
    cfg=m['config'];dt=m['dispersive_update']['time_step_seconds']*1e15;times=a['probe_times_fs'];probe=a['probe_electric']
    labs=a['design_object_labels'];lookup=a['ade_c1_c2_c3_by_label'].astype(float);scene=cfg['geometry']
    materials={mat['id']:mat for mat in scene['materials']};records=[]
    checksum=__import__('hashlib').sha256(labs.transpose(2,1,0).tobytes(order='C')).hexdigest()
    assert checksum==m['geometry_translation']['label_xyz_sha256']
    assert labs.shape==a['design_epsilon'].shape and lookup.shape[0]==1+len(scene['objects'])
    assert not np.any(lookup[0]) and np.allclose(a['raw_epsilon'],a['design_epsilon'],rtol=1e-6)
    for i,obj in enumerate(scene['objects'],1):
        mat=materials.get(obj.get('material_id'),{});occupied=labs==i
        if mat.get('model')!='lorentz' or not occupied.any():continue
        assert np.allclose(a['design_epsilon'][occupied],mat['epsilon_inf'])
        r=constitutive(mat,lookup[i],dt)
        records.append({'id':mat['id'],'label':i,'cells':int(occupied.sum()),'eps_inf':mat['epsilon_inf'],'native_coefficients':lookup[i].tolist(),**r})
    raw=raw_probe(a,cfg['field_probe_um'],n);error=float(abs(raw-probe[-1]).max())
    peak=np.max(abs(a['fields']),axis=(1,2,3));tp=np.max(abs(probe),axis=0)
    checks={'physical_final_probe':bool(error<=2.e-6*max(np.max(abs(raw)),1e-10)),'native_ade':bool(records) and all(r['qualified'] for r in records),
       'material_placement':m['dispersive_update']['maximum_absolute_coefficient_error']<=3e-6,
       'nonzero_probe':bool((tp>0).all()),'nonzero_finite_field':bool(np.isfinite(a['fields']).all() and np.all(peak>0)),
       'physical_times':bool(len(times)==m['time_steps']+1 and np.array_equal(times,np.arange(len(times))*m['dispersive_update']['time_step_seconds']*1e15)),
       'target':m['performance']['platform']==('gpu' if cfg['device']=='gpu' else 'cpu')}
    return {'checks':checks,'probe_peak_xyz':tp.tolist(),'volume_peak_xyz':peak.tolist(),'final_probe_absolute_reconstruction_error':error,'material_controls':records,'label_sha256':checksum}


def analyze(state,out,device):
    assert sha(PROTOCOL)==DIGEST
    records={};pairs={};gates={};all_late={}
    for n in ((16,24) if device=='cpu' else (16,)):
        for solver in (('fdtdx','meep') if device=='cpu' else ('fdtdx',)):
            for d in ((45,90) if device=='cpu' else (90,)):
                for role in ('full','weak'):
                    folder,m=find(state,solver,device,n,d,role)
                    with np.load(folder/'arrays.npz',allow_pickle=False) as a:
                        fit=late(a['probe_times_fs'],a['probe_electric'][:,1],m['config']['wavelength_um'],d)
                        case=f'{solver}-{device}-r{n}-{d}fs-{role}'
                        rec={'job':folder.name,'raw_sha256':sha(folder/'arrays.npz'),'implementation_sha256':sha(folder/'implementation.zip'),
                            'actual_device':m['actual_device'],'device_name':m['device_name'],'native_versions':m['versions'],
                            'time_steps':m['time_steps'],'grid_xyz':m['grid_shape'],'actual_duration_fs':m['actual_duration_fs'],
                            'timings':m['timings'],'source_um':m['source']['position_um'],'probe_um':m['field_probe']['position_um'],'late_window':fit}
                        if device=='gpu':
                            kick=m['source']['current_check'];rel=abs(kick['actual_zero_field_delta_Ey']/kick['expected_zero_field_delta_Ey']-1.)
                            rec['current_check']=kick;gates[case+'_fixed_native_source']=rel<=2.e-6
                        if solver=='fdtdx':
                            rec['physical_checks']=fdtdx_checks(a,m,n);rec['performance']=m['performance']
                            rec['storage_labels_xyz_epsilon_sha256']=m['geometry_translation']['epsilon_xyz_sha256']
                            gates[case+'_physical']=all(rec['physical_checks']['checks'].values())
                    records[case]=rec;all_late[(solver,n,d,role)]=fit
                f,w=[all_late[(solver,n,d,role)] for role in ('full','weak')]
                sample=complex(*f['phasor_re_im'][-1])/complex(*w['phasor_re_im'][-1]);ok=f['qualified'] and w['qualified']
                pairs[(solver,n,d)]=(sample,ok)
                if d==90:gates[f'{solver}-r{n}-90fs-settling_and_effect']=bool(ok and abs(sample-1)>=.01)
    comparisons={}
    def compare(key,a,b):
        ra,va=a;rb,vb=b;diff=abs(abs(ra)-abs(rb));relative=diff/abs(rb);phi=abs(float(np.angle(ra/rb)))
        cross='vs_Meep' in key
        comparisons[key]={'matched_qualified':va and vb,'phase_difference_rad':phi if va and vb else None,
            'absolute_magnitude_difference':diff if va and vb else None,'relative_magnitude_difference':relative if va and vb else None,
            'diagnostic_raw_ratio_A':[ra.real,ra.imag],'diagnostic_raw_ratio_B':[rb.real,rb.imag]}
        gates[key]=bool(va and vb and (diff if cross else relative)<=.15 and phi<=.18)
    if device=='cpu':
        for n in (16,24):compare(f'r{n}_90fs_vs_Meep',pairs[('fdtdx',n,90)],pairs[('meep',n,90)])
        compare('r16_to_r24_90fs',pairs[('fdtdx',16,90)],pairs[('fdtdx',24,90)])
    else:
        for role in ('full','weak'):
            gf,gm=find(state,'fdtdx','gpu',16,90,role);cf,cm=find(state,'fdtdx','cpu',16,90,role)
            with np.load(gf/'arrays.npz') as ga,np.load(cf/'arrays.npz') as ca:
                q={'label_exact':bool(np.array_equal(ga['design_object_labels'],ca['design_object_labels'])),
                   'epsilon_exact':bool(np.array_equal(ga['design_epsilon'],ca['design_epsilon'])),
                   'coef_max_absolute_error':float(abs(ga['ade_c1_c2_c3_by_label']-ca['ade_c1_c2_c3_by_label']).max())}
                coordinate_keys=['probe_times_fs',*(f'raw_{axis}_um' for axis in 'xyz'),*(f'design_{axis}_um' for axis in 'xyz')]
                q['coordinate_axes_exact']=all(np.array_equal(ga[key],ca[key]) for key in coordinate_keys)
                q['cpu_job']=cf.name
                q['gpu_job']=gf.name
                q['cpu_raw_sha256']=sha(cf/'arrays.npz')
                q['gpu_raw_sha256']=sha(gf/'arrays.npz')
                # Preserve all Cartesian components separately, including weaker signals.
                # Only the preregistered Ey probe and total field norms determine the numerical gate.
                component_errors={}
                for name in ('probe_electric','raw_fields','fields'):
                    gpu_values,cpu_values=ga[name],ca[name]
                    if name=='probe_electric':
                        gpu_values,cpu_values=gpu_values.T,cpu_values.T
                    errors={}
                    for axis,actual,reference in zip('xyz',gpu_values,cpu_values,strict=True):
                        denominator=float(np.linalg.norm(reference.astype(float)))
                        errors[axis]=float(np.linalg.norm(actual.astype(float)-reference)/denominator) if denominator>0 else None
                    component_errors[name]=errors
                q['relative_L2_by_component']=component_errors
                for name,key in [('probe','probe_electric'),('volume','fields')]:
                    g,c=ga[key],ca[key]
                    if key=='probe_electric':g,c=g[:,1],c[:,1]
                    q[name+'_relative_L2']=float(np.linalg.norm(g-c)/np.linalg.norm(c))
            comparisons[role]=q;gates[role+'_device_comparison']=q['coordinate_axes_exact'] and q['label_exact'] and q['epsilon_exact'] and q['coef_max_absolute_error']<=2e-6 and q['probe_relative_L2']<=3e-4 and q['volume_relative_L2']<=3e-4
        f,w=[find(state,'fdtdx','cpu',16,90,r) for r in ('full','weak')];z=[];cpu_valid=True
        for folder,m in (f,w):
            with np.load(folder/'arrays.npz') as a:
                fitted=late(a['probe_times_fs'],a['probe_electric'][:,1],1.55,90);z.append(complex(*fitted['phasor_re_im'][-1]))
                cpu_valid=cpu_valid and fitted['qualified']
        actual,valid=pairs[('fdtdx',16,90)];baseline=z[0]/z[1]
        rel=abs(abs(actual)/abs(baseline)-1);ph=abs(float(np.angle(actual/baseline)))
        comparisons['paired_ratio']={'relative_magnitude':rel,'phase_rad':ph}
        gates['paired_ratio']=bool(cpu_valid and valid and max(rel,ph)<=3e-4)
    doc={'schema':'isophotonix-fdtdx-lorentz-layout-validation','version':1,'protocol_sha256':DIGEST,'device':device,
          'gates':gates,'passed_all':all(gates.values()),'cases':records,'paired_response':comparisons,
          'ratio_by_case':{f'{s}-r{n}-{d}fs':{'real':z.real,'imag':z.imag,'magnitude':abs(z),'phase_rad':float(np.angle(z)),'qualified':v} for (s,n,d),(z,v) in pairs.items()}}
    from analyze_periodic_fdfd import compact_save
    compact_save(out,doc);print(gates,comparisons,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','gpu'],required=True);a=p.parse_args();analyze(a.state,a.output,a.device)
