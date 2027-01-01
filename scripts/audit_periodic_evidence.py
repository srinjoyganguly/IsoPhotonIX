"""Independently recover the signed periodic spectra, normalization, and statistical controls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

if __package__:
    from .check_benchmark_manifest import packed_result
else:
    from check_benchmark_manifest import packed_result

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/verification';DATA=ROOT/'datasets'


def read(p):return json.loads(p.read_bytes())


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def maximum(x):return float(np.max(abs(x),initial=0.))


def audit_native(path,protocol,window,*,slant=False):
    n=read(path);spec=read(protocol)
    if digest(protocol)!=n['protocol_sha256']:raise ValueError('Native protocol hash mismatch '+str(path))
    program='measure_ansys_slant.py' if slant else 'measure_periodic_te.py'
    if n['procedure_sha256' if slant else 'implementation_sha256']!=digest(ROOT/'scripts'/program):
        raise ValueError('Unverified native boundary/port implementation '+str(path))
    if slant:
        v=n['complex_receiver'];h=np.array(v['real'])+1j*np.array(v['imag'])
        h=h[:,:,:,None,:];w=np.array([n['wavelength_um']]);period=spec['period_um']
        nt,nb=spec['index_top'],spec['index_bottom'];s=n['source_and_planes_um'];qnames=('left','right')
        pol='TE'
        if n['case'] not in spec['cases']:raise ValueError('Unregistered slanted geometry.')
    else:
        field=n['native_modal_fields'];h=np.stack([np.array(field[k]['real'])+1j*np.array(field[k]['imag']) for k in ('reference','device')])
        w=np.array(n['wavelength_um']);s=n['physical_planes_um'];qnames=('incident_monitor','transmission_monitor')
        if 'geometry' in spec:
            period=spec['geometry']['period_um'];nt=nb=1.
        else:
            case=spec['cases'][0];period=case['period_um'];nt,nb=case['top_index'],case['bottom_index']
        if abs(period-n['actual_period_um'])>1e-12:raise ValueError('Native period drift.')
        pol=n['polarization']
    orders=np.array(n['orders']);i0=np.flatnonzero(orders==0).item();x=orders/period
    q={};k={};k0=2*np.pi/w[:,None]
    for side,index in [('left',nt),('right',nb)]:
        k[side]=2*np.pi*np.sqrt(((index/w[:,None])**2-x[None,:]**2).astype(complex))
        q[side]=k[side]/k0/(index**2 if pol=='TM' else 1.)
    # Raw electric/magnetic Fourier coefficients are resolved by solving the
    # local two-wave system directly, before projecting to the two boundaries.
    def waves(fields,side):
        A=np.stack((np.stack((np.ones_like(q[side]),np.ones_like(q[side])),axis=-1),
                    np.stack((q[side],-q[side]),axis=-1)),axis=-2)
        return np.linalg.solve(A,np.moveaxis(fields,0,-1)[...,None])[...,0]
    ref=waves(h[0,0],'left');incoming=ref[:,i0,0,None]
    incface=incoming*np.exp(1j*k['left'][:,i0,None]*(s['front']-s[qnames[0]]))
    back=(waves(h[1,0],'left')[:,:,1]-ref[:,:,1])*np.exp(-1j*k['left']*(s['front']-s[qnames[0]]))
    forward=waves(h[1,1],'right')[:,:,0]*np.exp(1j*k['right']*(s['rear']-s[qnames[1]]))
    errors={};calibration={}
    for label,side,a,flux in [('r','left',back/incface,n['flux_R']),('t','right',forward/incface,n['flux_T'])]:
        refc=np.asarray(n[label+'_real'])+1j*np.asarray(n[label+'_imag'])
        power=abs(a)**2*q[side].real/q['left'][:,i0,None].real
        errors[label]={'complex_rebuild':maximum(a-refc),'power_rebuild':maximum(power-np.asarray(n['order_'+label.upper()])),
                       'sum_signed_orders_minus_independent_flux':(power.sum(axis=1)-np.asarray(flux)).tolist()}
        calibration[label]=a
    if max(v[k] for v in errors.values() for k in ('complex_rebuild','power_rebuild'))>3e-13:
        raise ValueError('Raw plane reconstruction differs from committed normalization.')
    return dict(raw_sha256=digest(path),window=window,physical_planes=s,errors=errors,source_face_coordinates=program,
                independent_normal_power_residual=maximum(np.asarray(n['flux_R'])+np.asarray(n['flux_T'])-1),
                calibrated_backward_reference_ratio=maximum(ref[:,i0,1]/incoming[:,0])),calibration


def gpu_checks():
    jobs=DATA/'ansys-slant/studio/runs';saved=DATA/'periodic-te/targets-v2'
    receipt=read(DOC/'periodic-gpu-targets.json');results={}
    for kind,r in receipt.items():
        cpu=read(saved/(kind+'-cpu.json'))['id'];gpu=r['job']
        cc,gc=(read(jobs/j/'config.json') for j in (cpu,gpu))
        if {**cc,'device':'gpu'}!=gc:raise ValueError('Different physical projects.')
        refs,actual=(jobs/j/'arrays.npz' for j in (cpu,gpu))
        if digest(actual)!=r['sha256']:raise ValueError('GPU job array digest mismatch.')
        with np.load(refs,allow_pickle=False) as a,np.load(actual,allow_pickle=False) as b:
            if a.files!=b.files:raise ValueError('Incompatible spectral outputs.')
            diff={}
            for k in a.files:
                av,bv=a[k],b[k]
                if av.shape!=bv.shape or av.dtype!=bv.dtype or not(np.isfinite(av).all() and np.isfinite(bv).all()):
                    raise ValueError('Nonfinite or incompatible actual native results: '+k)
                diff[k]=maximum(av.astype(complex)-bv)
            if not (a['valid_bin'].all() and b['valid_bin'].all()):raise ValueError('Unqualified actual bins.')
        reported=r['maximum_absolute_differences_from_cpu']
        if set(reported)!=set(diff) or any(abs(diff[k]-reported[k])>1e-15 for k in diff):raise ValueError('CPU/GPU mismatch calculation changed.')
        results[kind]=dict(cpu_sha256=digest(refs),gpu_sha256=digest(actual),arrays=len(diff),all_entries_finite=True,
                           maximum_difference=max(diff.values()),active_device=r['placement'])
    return results


def all_signed_basis_changes(record,which,job_root):
    selected=record[which];pairs=[];identities=[]
    for h in ('31','63'):
        folder=job_root/selected[h]['job'];arrays=folder/'arrays.npz'
        with np.load(arrays,allow_pickle=False) as values:
            if not values['valid_bin'].all():raise ValueError('Unqualified Fourier basis study.')
            keep=np.flatnonzero(abs(values['orders'])<=4)
            pairs.append(np.stack((values['power_r'][:,keep],values['power_t'][:,keep])))
            identities.append(digest(arrays))
    delta=abs(pairs[1]-pairs[0]);port,freq,order=np.unravel_index(delta.argmax(),delta.shape)
    return {'max_all_propagating_order_power_change':float(delta.max()),'wavelength_index':int(freq),
            'signed_order':int(order)-4,'port':('reflection','transmission')[int(port)],
            'array_sha256_for_31_and_63':identities}


def design():
    from scipy.stats import beta
    r=packed_result('design-tolerance-results');s=r['tolerance_trials'];rng=np.random.default_rng(s['sampling']['seed'])
    lo=np.array([a['values'][0] for a in s['axes']]);hi=np.array([a['values'][1] for a in s['axes']])
    expected=rng.uniform(lo,hi,(s['count'],len(lo)))
    coords=np.array([v['coordinates'] for v in s['rows']])
    if maximum(coords-expected)>5e-15:raise ValueError('The declared PCG64 draws differ from realized coordinates.')
    jobs=DATA/'design-tolerance/studio/runs';scores=[]
    for case in s['rows']:
        path=jobs/case['job_id'];cfg=read(path/'config.json');arr=np.load(path/'arrays.npz',allow_pickle=False)
        if not np.all(arr['valid_bin']):raise ValueError('Unresolved tolerance sample.')
        i=np.flatnonzero(arr['orders']==-1).item();scores.append(float(min(arr['power_t'][:,i])))
        if list(arr['wavelength_um'])!=s['wavelength_um'] or cfg['wavelength_um']!=s['wavelength_um']:raise ValueError('Different tolerance band.')
        arr.close()
        if abs(scores[-1]-case['score'])>1e-13:raise ValueError('Stored tolerance score differs from raw selected order.')
    k=sum(v>=s['threshold'] for v in scores);n=s['count']
    interval=[0. if not k else beta.ppf(.025,k,n-k+1),1. if k==n else beta.ppf(.975,k+1,n-k)]
    if not np.allclose(interval,s['process_uncertainty']['confidence_interval'],rtol=0,atol=1e-14):raise ValueError('Binomial interval did not reproduce.')
    return dict(draws=n,passes=k,cp95=interval,maximum_coordinate_error_um=maximum(expected-coords),
                smallest_sample_score_margin=min(abs(np.asarray(scores)-s['threshold'])),target_order=-1,
                native_selection_pass_to_date=r['finest_available_native_passed'],
                all_order_basis={name:all_signed_basis_changes(r,name,jobs if name=='first_draw_refinement' else DATA/'project-sweeps/studio/runs')
                                for name in ('original_basis','selected_basis','first_draw_refinement')},
                limitations='The confidence interval is conditional on the stated independent uniform model. Only a subset was checked at the higher Fourier bases.')


def audit():
    cases={};p=DOC/'periodic-tm-blazed-protocol.json'
    tm=read(DOC/'periodic-tm-blazed.json');basis=tm['bases'][-1]
    direct=np.asarray(basis['order_T'])-np.asarray(read(p)['sources'][0]['T_p_measured'])
    if abs(maximum(direct)-basis['vendor_comparisons'][0]['max_abs'])>=1e-15:raise ValueError('Vendor signed-order arithmetic mismatch.')
    cases['tm_blaze'],_=audit_native(DATA/'periodic-te/blazed-extended/tidy-blazed-tm-nx384.json',p,[640,160])
    sc=read(DOC/'periodic-ansys-slant.json')
    for name,r in sc['cases'].items():
        fine=r['independent_native'][-1]
        cases['slanted_'+name],_=audit_native(DATA/'ansys-slant/native'/fine['file'],DOC/'periodic-ansys-slant-protocol.json',fine['windows_um_c'],slant=True)
    design_input=DATA/'design-tolerance/selected-native-input.json'
    for fn in sorted((DATA/'design-tolerance').glob('native-*/*-nx*.json')):
        n=read(fn);window=n['settling_windows_um_c'];label=f'design_r{n["cells_per_period"]}_{window[0]}_{window[1]}'
        cases[label],_=audit_native(fn,design_input,window)
    return dict(schema=1,method='Independent two-by-two wave-system solution on saved raw E/H harmonics, signed plane transport, admittance normalization, integrated flux comparison, raw target/draw replay and binomial interval. Reported phases against commercial references are limited to their documented gauge.',native=cases,
                Tidy_primary_max_power_residual=maximum(direct),Tidy_primary_power_RMS=float(np.sqrt(np.mean(direct**2))),
                gpu=gpu_checks(),tolerance=design())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.write_text(json.dumps(audit(),indent=2,allow_nan=False)+'\n')
