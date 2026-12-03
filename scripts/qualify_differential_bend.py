"""Extend temporary windows where prescribed, evaluate both terminal placements, and retain failed curvature gates."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.differential_bend import APERTURE_PROTOCOL, LOAD_PROTOCOL, PROTOCOL, VENDORS, WAVES, name, run_case
from scripts.differential_bend_resonance import resonance_sensitivity
from scripts.differential_bend_analysis import (angular, evaluate, fingerprint, read_stage, report_case, residual,
                                              straight, _ranges)


CENTRES=[int(np.argmin(abs(WAVES-x))) for x in (1.5483870967741937,1.55)]


def longer_required(data,vendor,mesh,placement):
    base=evaluate(data,vendor,mesh,placement)
    follow=set()
    worst=None
    for angle in (90,270):
        signed=int(angle==270)
        for role in ('x','y','isolation','arc'):
            meta,raw=read_stage(data,vendor,mesh,angle,role,placement)
            if residual(raw)>1e-4:
                follow.add(role)
            if role in ('x','y'):
                v=straight(raw,signed,1.)
                score=float(np.max(abs(v['backward'][CENTRES])))
                if all(v['power_error'][CENTRES]<=.02) and (worst is None or score>worst[0]):
                    worst=(score,role,angle)
        if any(base['angles'][angle]['dt'][CENTRES]>.02) or any(base['window_phase'][CENTRES]>.05):
            follow.add('arc')
    # If a compact fixture fails its time gate, repeat both signed launches.
    stages={(angle,role) for angle in (90,270) for role in follow}
    if placement=='nominal' and worst:
        stages.add((worst[2],worst[1]))
    return sorted(stages)


def extension_checks(data,vendor,mesh,placement,scales):
    changes={};checks=np.ones(len(WAVES),dtype=bool)
    for (a,role),scale in scales.items():
        m,raw=read_stage(data,vendor,mesh,a,role,placement)
        _,long=read_stage(data,vendor,mesh,a,role,placement,scale)
        direction=int(a==270)
        key=f'{a}-{role}'
        n=len(raw['time_um_c'])
        if n>len(long['time_um_c']) or not np.array_equal(raw['time_um_c'],long['time_um_c'][:n]):
            raise ValueError('Native time grids do not share the initial acquisition window.')
        delta_trace=np.max(abs(raw['projections']-long['projections'][:n]))
        entry={'initial_field_residual':residual(raw),'extended_field_residual':residual(long),'initial_raw_sha256':m['arrays_sha256'],
               'common_native_window_samples':n,'common_native_projection_max_abs_diff':float(delta_trace),
               'common_native_projection_max_diff_over_peak':float(delta_trace/np.max(abs(raw['projections'])))}
        if role=='arc':
            before={f:read_stage(data,vendor,mesh,a,f,placement) for f in ('x','y','arc','isolation')}
            after={f:read_stage(data,vendor,mesh,a,f,placement,scales.get((a,f),1)) for f in before}
            initial=angular(before,a,1.)
            extended=angular(after,a,1.)
            change=abs(extended['t']-initial['t'])
            entry['center_through_complex_change']=change[CENTRES].tolist()
            entry['center_return_complex_change']=abs(extended['r']-initial['r'])[CENTRES].tolist()
            entry['band_max_abs_through_complex_change']=float(change.max())
        if role in ('x','y'):
            initial=straight(raw,direction,1.);extended=straight(long,direction,1.)
            delta=np.maximum(abs(initial['backward']-extended['backward']),abs(initial['through'][:,0]-extended['through'][:,0]))
            checks &= delta<=.01
            entry.update(max_complex_change=float(np.max(delta)),center_complex_change=delta[CENTRES].tolist(),
                         failed_ranges=_ranges(delta>.01))
        changes[key]=entry
    return checks,changes


def vendor_comparison(e,vendor,mesh,source):
    """Separate prior local bent eigenmode models from the public loaded-ring observables."""
    R=VENDORS[vendor][0];length=np.pi*R
    data=source['independent_bent_mode_prediction']
    model=data['cases'][vendor]['samples']
    idx=CENTRES[-1]
    central=[angle['final'][axis]['beta'][idx] for angle in e['angles'].values() for axis in ('x','y')]
    beta=float(np.mean(central))
    excess=np.angle(e['q'][idx]*np.exp(-1j*beta*length))
    rows=[]
    for s in model:
        if s['mesh'] not in (mesh,64) or s['signed_R_um'] is not None:
            continue
        pair=[v for v in model if v['mesh']==s['mesh'] and v['window_um']==s['window_um'] and v['signed_R_um'] is not None]
        positive=next(v for v in pair if v['signed_R_um']>0)
        negative=next(v for v in pair if v['signed_R_um']<0)
        n0=s['n_eff'][2]
        plus,minus=positive['n_eff'][2],negative['n_eff'][2]
        k=2*np.pi/1.55
        # Both signed-coordinate assignments are reported. A coarse local Cartesian
        # modesolver can change under a reflected mesh even in an isotropic medium.
        pred=[k*length*(.5*(3*nlong-nshort)-n0) for nlong,nshort in ((minus,plus),(plus,minus))]
        pred_mean=k*length*(.5*(plus+minus)-n0)
        rows.append({'model_mesh':s['mesh'],'window_um':s['window_um'],'straight_neff':n0,
                     'plus_bend_neff':plus,'minus_bend_neff':minus,
                     'mean_sign_curvature_excess_rad':pred_mean,'candidate_signed_excess_rad':pred,
                     'mean_sign_excess_residual_rad':float(np.angle(np.exp(1j*(excess-pred_mean)))),
                     'signed_excess_residual_rad':[float(np.angle(np.exp(1j*(excess-x)))) for x in pred]})
    vendor_refs=source['references'][vendor]
    loaded=vendor_refs['loaded_ring']
    loaded_summary={k:v for k,v in loaded.items() if k in ('central_peak_um','published_drop_peak_wavelengths_um',
                    'neighbor_FSR_nm_lower_and_upper','effective_loaded_roundtrip_group_delay_fs_lower_and_upper')}
    result={'fdtd_half_arc_curvature_excess_rad_1550':float(excess),'prior_local_tidy3d_bent_mode_rows':rows,
            'public_loaded_ring':loaded_summary,'published_isolated_90_and_270_pair':False,
            'public_example_url':vendor_refs['final_fdtd_article' if vendor=='lumerical' else 'add_drop_article']}
    if vendor=='lumerical':
        p=vendor_refs['loaded_ring_ports'][0]
        n_gpu=np.mean([e['angles'][a]['final'][axis]['beta'][CENTRES[0]] for a in (90,270) for axis in ('x','y')])*p['mode_wavelength_um']/(2*np.pi)
        result['straight_port_only']={'wavelength_um':p['mode_wavelength_um'],'public_neff':p['neff'],'local_mean_neff':n_gpu,
                                     'delta_neff':n_gpu-p['neff'],'apertures_um':[p['aperture_yz_um'],[2.,2.]]}
    return result


def summarize(data,output,allow_partial=False,spectra_path=None):
    vendor_path=Path('docs/verification/isolated-ring-vendor-references.json')
    vendors=json.loads(vendor_path.read_bytes())
    output_rows={};timings={};cases={};pending={};switches=set();sources=set();versions=set()
    for vendor in VENDORS:
        for mesh in (20,24):
            for placement in ('nominal','moved'):
                key=f'{vendor}-r{mesh}-{placement}'
                def present(a,f,scale):
                    stage=name(vendor,mesh,a,f,placement,scale)+'-matched-loss'
                    return (data/(stage+'.json')).is_file() and (data/(stage+'.npz')).is_file()
                missing=[f'{a}-{f}-t1' for a in (90,270) for f in ('x','y','isolation','arc') if not present(a,f,1)]
                if missing:
                    pending[key]=missing
                    if allow_partial: continue
                    raise ValueError(f'Missing native cases for {key}: {missing}')
                expected=longer_required(data,vendor,mesh,placement)
                scales={(a,f):2 for a,f in expected if present(a,f,2)}
                missing=[f'{a}-{f}-t2' for a,f in expected if (a,f) not in scales]
                if missing:
                    pending[key]=missing
                    if not allow_partial: raise ValueError(f'Missing time extensions for {key}: {missing}')
                e=evaluate(data,vendor,mesh,placement,scales)
                e['native_initial_windows']=(evaluate(data,vendor,mesh,placement)['window_samples']
                                             if scales else e['window_samples'])
                control,changes=extension_checks(data,vendor,mesh,placement,scales)
                e['valid'] &= control
                if missing: e['valid'][:]=False
                cases[vendor,mesh,placement]=e
                rec=report_case(e)
                rec.pop('acquisitions')
                rec['required_extensions']=[f'{a}-{f}' for a,f in expected]
                rec['initial_and_extended_controls']=changes
                rec['vendor_context']=vendor_comparison(e,vendor,mesh,vendors)
                rec['return_phase_valid_ranges']={str(a):_ranges(v['r_phase']) for a,v in e['angles'].items()}
                output_rows[key]=rec
    for path in sorted(data.glob('*-matched-loss.json')):
        m=json.loads(path.read_bytes());p=m['performance']
        switches.add(m['config'].get('source_switch_end_sigma',8))
        sources.add(json.dumps(m['sources'],sort_keys=True))
        versions.add(json.dumps(m['versions'],sort_keys=True))
        if m['arrays_sha256']!=fingerprint(path.with_suffix('.npz')):
            raise ValueError(f'Acquisition checksum failure: {path.name}')
        timings[path.stem]={'native_receipt_sha256':fingerprint(path),'raw_sha256':m['arrays_sha256'],
            'acquisition_id':p['acquisition_id'],'device':p['device'],'device_kind':p['device_kind'],
            'grid':p['grid_shape'],'cells':p['cells'],'steps':p['steps'],'dt_s':p['dt_seconds'],
            'simulated_fs':p['simulated_time_fs'],'compile_s':p['compile_seconds'],
            'synchronized_s':p['synchronized_step_seconds'],'cuda_event_s':p['cuda_event_elapsed_seconds'],'wall_s':m['wall_s']}
    combined={}
    for vendor in VENDORS:
        if not all((vendor,mesh,placement) in cases for mesh in (20,24) for placement in ('nominal','moved')):
            continue
        within={};margins={}
        for mesh in (20,24):
            nom=cases[vendor,mesh,'nominal'];alt=cases[vendor,mesh,'moved']
            power=abs(abs(nom['q'])**2-abs(alt['q'])**2)
            phi=abs(np.angle(nom['q']*alt['q'].conj()))
            within[mesh]=nom['valid']&alt['valid']&(power<=.02)&(phi<=.05)
            margins[str(mesh)]={'local_and_moved_load_pass_ranges':_ranges(within[mesh]),
                'center_delta_ratio_power':power[CENTRES].tolist(),'center_delta_phase_rad':phi[CENTRES].tolist()}
        lo=cases[vendor,20,'nominal'];hi=cases[vendor,24,'nominal']
        dp=abs(hi['q'])**2-abs(lo['q'])**2
        dphi=np.angle(hi['q']*lo['q'].conj())
        def straight_phase(result):
            beta=np.mean([row['final'][axis]['beta'] for row in result['angles'].values() for axis in ('x','y')],axis=0)
            return np.pi*VENDORS[vendor][0]*beta
        straight_mesh_phase=straight_phase(hi)-straight_phase(lo)
        curvature_mesh_phase=np.angle(np.exp(1j*(dphi-straight_mesh_phase)))
        winding=(lo['winding']==hi['winding']) & lo['conditional_branch'] & hi['conditional_branch']
        local=within[20]&within[24]
        resolved=local&(abs(dp)<=.02)&(abs(dphi)<=.10)
        ng=(lo['ng']+hi['ng'])/2
        shift=1000*WAVES**2*dphi/(2*np.pi*np.pi*VENDORS[vendor][0]*ng)
        returns={}
        for angle in (90,270):
            source_reflection=lo['angles'][angle]['final']['r']
            refined_reflection=hi['angles'][angle]['final']['r']
            delta_power=abs(refined_reflection)**2-abs(source_reflection)**2
            delta_angle=np.angle(refined_reflection*source_reflection.conj())
            usable=local.copy()
            for mesh in (20,24):
                baseline=cases[vendor,mesh,'nominal']['angles'][angle]
                shifted=cases[vendor,mesh,'moved']['angles'][angle]
                # Both placements must resolve the coherent return above their measured floor.
                usable &= baseline['r_phase'] & shifted['r_phase']
                usable &= abs(np.angle(baseline['final']['r']*shifted['final']['r'].conj()))<=.05
            returns[str(angle)]={
                'eligible_fixed_plane_return_phase_ranges':_ranges(usable),
                'mesh_phase_pass_ranges':_ranges(usable & (abs(delta_angle)<=.10)),
                'center':[{'wavelength_um':WAVES[i],'r20_power':abs(source_reflection[i])**2,
                           'r24_power':abs(refined_reflection[i])**2,'signed_power_change':delta_power[i],
                           'resolved_wrapped_phase_change_rad':float(delta_angle[i]) if usable[i] else None}
                          for i in CENTRES]}
        sensitivity=resonance_sensitivity(vendor,VENDORS[vendor][0],cases,CENTRES,WAVES,local,winding)
        loaded=vendors['references'][vendor]['loaded_ring']
        external=sorted(loaded['effective_loaded_roundtrip_group_delay_fs_lower_and_upper'])
        for row in sensitivity['rows']:
            observed=row['no_line_fit_check']['full_ring_delay_fs_range']
            row['published_loaded_ring_delay_context']={
                'adjacent_FSR_derived_delay_fs_range':external,'central_loaded_peak_um':loaded['central_peak_um'],
                'isolated_minus_loaded_extreme_envelope_fs':[observed[0]-external[1],observed[1]-external[0]],
                'ranges_overlap':max(observed[0],external[0])<=min(observed[1],external[1]),
                'scope':'Adjacent public loaded-ring peak spacings span a wider spectral region. This comparison includes effects of the absent bus couplers, differing group dispersion and source-data precision. Overlap is descriptive, not an isolated-bend accuracy gate.'}
        combined[vendor]={'conditional_full_ring_sensitivity':sensitivity,
            'terminal_placement':margins,'weak_returns':returns,'joint_local_pass_ranges':_ranges(local),
            'mesh_power_pass_ranges':_ranges(local&(abs(dp)<=.02)),'mesh_phase_pass_ranges':_ranges(local&(abs(dphi)<=.10)),
            'joint_mesh_pass_ranges':_ranges(resolved),'conditional_winding_consistent_ranges':_ranges(winding),
            'secondary_curvature_excess_within_0p10_rad_ranges':_ranges(local&(abs(curvature_mesh_phase)<=.10)),
            'secondary_curvature_excess_scope':'Mesh difference of measured differential phase after subtracting equal-length signed straight propagation. This diagnostic can reveal cancellation inside the total phase budget; it does not redefine the registered total-phase gate.',
            'ring_equivalent_wavelength_budget_pass_ranges':_ranges(resolved&winding&(abs(shift)<=1.)),
            'center_observations':[{'wavelength_um':WAVES[i],'mesh_delta_power':dp[i],'wrapped_mesh_delta_rad':dphi[i],
                'straight_half_arc_mesh_prediction_rad':straight_mesh_phase[i],
                'measured_phase_mesh_delta_beyond_straight_rad':curvature_mesh_phase[i],
                'full_loop_wrapped_model_delta_rad':float(np.angle(np.exp(2j*dphi[i]))),
                'conditional_signed_shift_nm':float(shift[i]) if winding[i] and ng>0 else None,
                'joint_acquisition_valid':bool(local[i]),'mesh_power_pass':bool(local[i] and abs(dp[i])<=.02),
                'mesh_phase_pass':bool(local[i] and abs(dphi[i])<=.10),'conditional_winding_consistent':bool(winding[i]),
                'ring_equivalent_1nm_pass':bool(resolved[i] and winding[i] and abs(shift[i])<=1.)} for i in CENTRES]}
    result={'schema':1,'all_registered_acquisitions_complete':not pending,'pending':pending,'protocol_sha256':{p:fingerprint(Path(p)) for p in (PROTOCOL,LOAD_PROTOCOL,APERTURE_PROTOCOL)},
            'vendor_reference_file':vendor_path.name,'vendor_reference_sha256':fingerprint(vendor_path),'wavelength_um':WAVES.tolist(),
            'scope':'DFT modal waves on finite matched complementary bends. Every published vendor power spectrum is a loaded-ring observable. The local signed bent-mode comparisons are independent model diagnostics, and absolute winding remains conditional on the straight guide. The measured ratio is insensitive to a common sign.',
            'cases':output_rows,'mesh_comparisons':combined,'acquisitions':timings,
            'total_cuda_events_s':sum(s['cuda_event_s'] for s in timings.values()),
            'total_worker_wall_s':sum(s['wall_s'] for s in timings.values())}
    if len(sources)!=1 or len(versions)!=1 or len({m['acquisition_id'] for m in timings.values()})!=len(timings):
        raise ValueError('Expected distinct launches and a common numerical implementation/environment.')
    result['source_file_sha256']=json.loads(sources.pop())
    result['solver_versions']=json.loads(versions.pop())
    if len(switches)!=1:
        raise ValueError('A qualification requires a single measured temporal-source family.')
    result['gaussian_switch_end_sigma']=switches.pop()
    if result['gaussian_switch_end_sigma']==12:
        from scripts.differential_bend_source import SOURCE_PROTOCOL
        result['protocol_sha256'][SOURCE_PROTOCOL]=fingerprint(Path(SOURCE_PROTOCOL))
        result['historical_source_contrast']='differential-bend-source-crossover.json'
    if spectra_path is not None:
        if pending:
            raise ValueError('Portable spectra require all registered windows, including explicit failed optical gates.')
        def angles(get):
            return np.asarray([[[[get(cases[v,m,p],a) for a in (90,270)]
                    for p in ('nominal','moved')] for m in (20,24)] for v in VENDORS])
        def pairs(get):
            return np.asarray([[[get(cases[v,m,p]) for p in ('nominal','moved')]
                                for m in (20,24)] for v in VENDORS])
        np.savez_compressed(spectra_path,
            vendor=np.asarray(list(VENDORS)),cells_per_um=np.asarray([20,24]),angle_deg=np.asarray([90,270]),
            termination=np.asarray(['nominal','moved']),wavelength_um=WAVES,
            transmission_at_tangencies=angles(lambda e,a:e['angles'][a]['final']['t']),
            transmission_at_monitor_planes=angles(lambda e,a:e['angles'][a]['final']['forward']),
            return_at_input_monitor=angles(lambda e,a:e['angles'][a]['final']['r']),
            transmission_valid=angles(lambda e,a:e['angles'][a]['valid_t']),
            resolved_return_phase=angles(lambda e,a:e['angles'][a]['r_phase']),
            measured_straight_beta_x_rad_per_um=angles(lambda e,a:e['angles'][a]['final']['x']['beta']),
            measured_straight_beta_y_rad_per_um=angles(lambda e,a:e['angles'][a]['final']['y']['beta']),
            ratio_270_over_90=pairs(lambda e:e['q']),ratio_local_valid=pairs(lambda e:e['valid']),
            conditional_winding=pairs(lambda e:e['winding']),conditional_winding_valid=pairs(lambda e:e['conditional_branch']))
        result['portable_spectra']={'name':spectra_path.name,'bytes':spectra_path.stat().st_size,'sha256':fingerprint(spectra_path),
            'angle_array_axes':['vendor','cells_per_um','termination','angle_deg','wavelength_um'],
            'ratio_array_axes':['vendor','cells_per_um','termination','wavelength_um'],
            'convention':'Positive-exponent DFT, unit guided-mode power. The 90° launch is +x to +y, the 270° launch -x to -y. Both use incident +Ey and output +Ex laboratory modal gauges; both transported polarizations acquire the same sign. The input and output monitors are 0.75 um outward from the tangencies at (0,-R) and (R,0). Through at tangencies removes the two straight lengths with separately measured signed-direction beta. The coherent background-subtracted return is stored at its physical input monitor. The stored local masks precede comparison across meshes or terminal positions. Commercial publications do not supply these isolated transfer matrices.'}
    samples=data/'gpu-memory-samples.csv'
    if samples.exists():
        grouped={}
        with samples.open(newline='') as stream:
            for row in csv.DictReader(stream):
                case=row['native_case']
                if not case:continue
                used=int(row['device_wide_used_mib'])
                previous=grouped.setdefault(case,{'sample_count':0,'peak_sampled_device_used_mib':0})
                previous['sample_count']+=1
                previous['peak_sampled_device_used_mib']=max(previous['peak_sampled_device_used_mib'],used)
        result['sampled_device_memory']={'sampling_period_seconds':10,
            'scope':'Device-wide framebuffer in MiB, including the desktop and other allocations. Sampling began during Ansys r24 nominal. Earlier runs have no equivalent sample. The maximum is a lower bound on peak device-wide use. Per-process memory under WSL was unavailable.',
            'cases':grouped}
    output.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('extensions','summarize'));p.add_argument('--data',required=True,type=Path)
    p.add_argument('--spectra',type=Path,help='Optional compact complete-band data archive for a completed campaign.')
    p.add_argument('--allow-partial',action='store_true',help='Record completed measurements and explicit missing cases.')
    p.add_argument('--output',type=Path);p.add_argument('--vendor',choices=VENDORS);p.add_argument('--mesh',type=int,choices=(20,24))
    p.add_argument('--placement',choices=('nominal','moved'))
    p.add_argument('--worker',type=Path,help='Fresh FDTDX NVIDIA Python for each supplemental physical run.')
    args=p.parse_args()
    if args.action=='summarize':
        summarize(args.data,args.output,args.allow_partial,args.spectra)
    else:
        wanted=longer_required(args.data,args.vendor,args.mesh,args.placement)
        print('Predeclared time extensions:',wanted,flush=True)
        for a,f in wanted:
            import subprocess
            import sys
            native,_=read_stage(args.data,args.vendor,args.mesh,a,f,args.placement)
            script='scripts/differential_bend_source.py' if native['config'].get('source_switch_end_sigma')==12 else 'scripts/differential_bend.py'
            subprocess.run([str(args.worker or sys.executable),script,'--vendor',args.vendor,'--mesh',str(args.mesh),
                            '--angle',str(a),'--fixture',f,'--placement',args.placement,'--duration-scale','2',
                            '--output',str(args.data)],check=True)
