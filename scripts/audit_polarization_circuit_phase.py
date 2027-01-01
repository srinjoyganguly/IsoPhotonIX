"""Independent signed-area ellipse and two-port feedback audit of stored native measurements."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/verification';DATA=ROOT/'datasets'
PLANE={'xy':(0,1,'+z'),'xz':(0,2,'−y'),'yz':(1,2,'+x')}


def read(p):return json.loads(p.read_bytes())


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def maxabs(a):return float(np.max(abs(np.asarray(a)),initial=0))


def complex_fit(t,y,omega,t0):
    basis=np.column_stack((np.ones(len(t)),np.exp(-1j*omega*(t-t0)),np.exp(1j*omega*(t-t0))))
    # Complex orthogonal demodulation including the finite-window counterrotating term.
    h=basis.conj().T
    coeff=np.linalg.solve(h@basis,h@y)
    return (2*coeff[1]),(basis@coeff).real


def check_polarization(times,fields,reference):
    out={}
    for name,(x,y,normal) in PLANE.items():
        ref=reference[name];lo,hi=ref['requested_window_fs'];select=(times>=lo)&(times<=hi)
        t=times[select];e=fields[select][:,[x,y]];w=2*np.pi*.299792458/ref['wavelength_um'];origin=t[0]
        a,predicted=complex_fit(t,e,w,origin);first=t<(t[0]+t[-1])/2
        one,_=complex_fit(t[first],e[first],w,origin);two,_=complex_fit(t[~first],e[~first],w,origin)
        drift=float(np.linalg.norm(one-two)/np.linalg.norm(a))
        residual=float(np.linalg.norm(e-predicted)/np.linalg.norm(e-e.mean(axis=0)))
        if max(abs(drift-ref['diagnostics']['relative_half_window_phasor_drift']),abs(residual-ref['diagnostics']['relative_fit_residual']))>1e-12:
            raise ValueError('Point trace eligibility metrics differ.')
        M=np.stack((a.real,a.imag),axis=1)
        gram=M@M.T;power=float(np.trace(gram));area=float(np.linalg.det(M));extent=np.linalg.svd(M,compute_uv=False)
        stokes=np.array([gram[0,0]-gram[1,1],2*gram[0,1],2*area])/power
        ratio=float(np.sign(area)*extent[1]/extent[0])
        valid=(drift<=.05 and residual<=.05)
        if valid!=(ref['status']=='qualified') or ref['normal']!=normal:raise ValueError('Eligibility/plane orientation differs.')
        if valid:
            error=maxabs(stokes-ref['ellipse']['normalized_stokes'])
            if max(error,abs(ratio-ref['ellipse']['signed_minor_major']),abs(power/ref['ellipse']['S0_field_squared']-1))>1e-12:
                raise ValueError('Signed area, intensity or ellipticity does not reproduce.')
        else:
            if ref['ellipse'] is not None:raise ValueError('Unresolved harmonic has an accepted ellipse.')
            error=None;stokes=None;ratio=None
        out[name]=dict(axes=[x,y],oriented_normal=normal,status=ref['status'],maximum_Stokes_difference=error,
                       normalized_Stokes=None if stokes is None else stokes.tolist(),signed_minor_over_major=ratio,
                       full_window_residual=residual,between_halves_drift=drift)
    return out


def point():
    receipt=read(DOC/'point-polarization.json');cases={}
    for label,r in receipt['runs'].items():
        folder=(DATA/('uniaxial-qualification' if label=='prior_45_fs' else 'point-polarization')/'runs'/r['job'])
        raw=folder/'arrays.npz'
        if digest(raw)!=r['arrays_sha256']:raise ValueError('Stored native vector field hash changed.')
        with np.load(raw,allow_pickle=False) as v:
            t=v['probe_times_fs'];e=v['probe_electric']
        cases[label]=dict(raw_sha256=digest(raw),channels=check_polarization(t,e,r['planes']))
        if label=='long_120_fs':
            cases['early_from_same_120_fs']=dict(raw_sha256=digest(raw),channels=check_polarization(t,e,receipt['supplemental_early_window_from_same_long_control']))
    return cases


def native_matrix(folder,registered):
    normalized={};worst=0;hashes=registered['hashes']
    for direction in ('forward','reverse'):
        for stage in ('reference','device'):
            name=f'{stage}-{direction}-monitors.npz';fn=folder/name
            if digest(fn)!=hashes[name]:raise ValueError('Native modal stream checksum mismatch.')
            with np.load(fn,allow_pickle=False) as d:
                cols=[]
                for port in ('port1','port2'):
                    anchor=d[port+'_ey_anchor'];velocity=d[port+'_group_velocity']
                    if not (np.all(velocity[:,0]>0) and np.all(velocity[:,1]<0) and min(abs(anchor).ravel())>1e-8):
                        raise ValueError('Invalid native signed physical mode.')
                    signed=d[port+'_raw_alpha']*(anchor/abs(anchor))*np.sign(velocity)
                    worst=max(worst,maxabs(signed-d[port+'_alpha']));cols.append(signed)
                normalized[stage,direction]=np.stack(cols,axis=1);freq=d['frequency_per_um']
    incident=np.stack((normalized['reference','forward'][:,0,0],normalized['reference','reverse'][:,1,1]))
    s=np.stack((normalized['device','forward'][:,:,1].copy(),normalized['device','reverse'][:,:,1].copy()),axis=-1)
    # Both columns collect the physical left outward -x and right outward +x branch.
    for col,direction in enumerate(('forward','reverse')):
        field=normalized['device',direction]
        s[:,0,col]=field[:,0,1]/incident[col];s[:,1,col]=field[:,1,0]/incident[col]
    order=np.argsort(1/freq);s=s[order]
    fn=folder/'sparameters.npz'
    if digest(fn)!=hashes[fn.name]:raise ValueError('Native measured matrix checksum mismatch.')
    with np.load(fn,allow_pickle=False) as d:
        if not d['valid_bin'].all():raise ValueError('Native direct study has an unresolved wavelength.')
        serr=maxabs(s-d['s']);wave=d['wavelength_um'];sv=np.linalg.svd(s,compute_uv=False)[:,0]
        reciprocity=maxabs(s-s.transpose(0,2,1))
        if max(worst,serr,abs(max(sv)-registered['maximum_singular_value']),abs(reciprocity-registered['reciprocity_abs_max']))>1e-12:
            raise ValueError('Gauge, matrix normalization, passivity or reciprocity differs.')
    return s,wave,dict(s_matrix_sha256=digest(fn),raw_monitor_sha256={k:v for k,v in hashes.items() if 'monitors' in k},
        max_native_gauge_error=worst,max_normalized_S_error=serr,measured_max_singular_value=float(max(sv)),
        max_reciprocity_complex=reciprocity,minimum_relative_incident_power=np.min(abs(incident)**2/np.max(abs(incident)**2,axis=1)[:,None]).item())


def together(a,b):
    den=1-a[:,1,1]*b[:,0,0];out=np.empty_like(a)
    if np.min(abs(den))<1e-10:raise ValueError('Internal-port round-trip denominator is singular.')
    out[:,0,0]=a[:,0,0]+a[:,0,1]*b[:,0,0]*a[:,1,0]/den
    out[:,1,0]=b[:,1,0]*a[:,1,0]/den
    out[:,0,1]=a[:,0,1]*b[:,0,1]/den
    out[:,1,1]=b[:,1,1]+b[:,1,0]*a[:,1,1]*b[:,0,1]/den
    return out,float(min(abs(den)))


def circuits():
    from backend.dataset_catalog import required_report_bytes
    receipt=json.loads(required_report_bytes(DOC/'fabricated-circuit.json'))
    base=DATA/'fabricated-circuit-qualification'
    measurements={};checks={};rows={}
    for case in receipt['native_cases']:
        folder=base/'runs'/case['job'];ident=case['mesh'],case['device']
        measurements[ident],wave,checks[str(ident)]=native_matrix(folder,case)
    for mesh in (16,20):
        p=measurements[mesh,'primitive']
        for kind in ('zero','measured','analytic'):
            parts=[p]
            if kind=='measured':parts.append(measurements[mesh,'spacer'])
            if kind=='analytic':
                model=read(base/f'network-analytic-r{mesh}.json')['models']['gap']
                n=model['ports'][1];g=np.exp(4j*np.pi*(np.array(n['neff_real'])+1j*np.array(n['neff_imag']))/wave)
                prop=np.zeros_like(p);prop[:,0,1]=prop[:,1,0]=g;parts.append(prop)
            parts.append(p);joined,*remain=parts;den=[]
            for part in remain:
                joined,cond=together(joined,part);den.append(cond)
            ident=f'{kind}-r{mesh}';saved=read(base/f'result-{ident}.json')
            if not all(saved['valid_bin']):raise ValueError('Circuit solver accepted an unresolved network in the audit.')
            actual=np.array(saved['s_real'])+1j*np.array(saved['s_imag'])
            spectral_error=maxabs(joined-actual)
            if spectral_error>1e-12:raise ValueError('Independent multiple-reflection calculation differs.')
            direct=measurements[mesh,'short_pair' if kind=='zero' else 'long_pair']
            v=receipt['comparisons'][ident];limits=v['limits'];counts={'pass':0,'fail':0,'inconclusive':0};weak=0
            for row in v['rows']:
                r,c=(int(s)-1 for s in row['channel'][1:]);i=np.flatnonzero(wave==row['wavelength_um']).item()
                a,b=joined[i,r,c],direct[i,r,c];pa=abs(a)**2;pb=abs(b)**2
                strong=min(pa,pb)>limits['weak_power_threshold'];delta=abs(a-b)
                angle=np.angle(a*b.conjugate())
                good=abs(pa-pb)<=limits['power_tolerance'] and delta<=limits['complex_tolerance']
                good &= abs(angle)<=limits['phase_tolerance_rad'] if strong else delta<=limits['weak_complex_tolerance']
                flag='pass' if good else 'fail';counts[flag]+=1;weak+=not strong
                if (flag!=row['status'] or abs(row['signed_power_delta']-(pa-pb))>1e-11 or
                    (strong and abs(row['signed_phase_delta_rad']-angle)>1e-11) or
                    (not strong and row['signed_phase_delta_rad'] is not None)):
                    raise ValueError('Signed direct-vs-network phase, numerical gate or weak mask differs.')
            if counts!=v['qualification_counts']:raise ValueError('Physical gate totals differ.')
            rows[ident]=dict(independent_cascade_max_abs=spectral_error,minimum_internal_feedback_denominator=min(den),
                             max_direct_power_error=float(np.max(abs(abs(joined)**2-abs(direct)**2))),weak_count=weak,
                             strong_count=joined.size-weak,counts=counts)
    return dict(native=checks,network=rows)


def adverse_controls():
    if not __debug__:
        raise RuntimeError("Run audit checks with standard Python assertion verification enabled.")
    from backend.compact_network import solve_circuit
    from backend.direct_circuit import compare_direct
    from tests.test_compact_network import analytical, cascade, feedback

    base=DATA/'fabricated-circuit-qualification'
    native_qualification={}
    for case in ('zero','analytic'):
        comparison=compare_direct(read(base/f'network-{case}-r20.json'),
            read(base/('short_pair' if case=='zero' else 'long_pair')/'r20'/'compact-model.json'),
            weak_power_threshold=.99)
        weak=[r for r in comparison['rows'] if r.get('strong') is False]
        assert len(weak)==20
        for row in weak:
            error=abs(complex(*row['compact'])-complex(*row['direct']))
            assert abs(error-row['complex_abs_delta'])<1e-12
            assert row['signed_phase_delta_rad'] is None and row['phase_pass'] is None
            assert row['weak_pass']==(error<=.04)
        native_qualification[case]=dict(weak_phase_count_suppressed=len(weak),
            weak_amplitude_passes=sum(r['weak_pass'] for r in weak),statuses=comparison['qualification_counts'])
    assert native_qualification['zero']['weak_amplitude_passes']==20
    assert native_qualification['analytic']['weak_amplitude_passes']<20

    line=analytical([[0,1],[1,0]],['-x','+x'])
    line_result=solve_circuit(cascade(line,line,.37))
    for i,wave in enumerate(line_result['wavelength_um']):
        s=np.asarray(line_result['s_real'][i])+1j*np.asarray(line_result['s_imag'][i])
        phasor=np.exp(2j*np.pi*1.5*.37/wave)
        assert maxabs(s-np.array([[0,phasor],[phasor,0]]))<1e-12
        assert line_result['phase_valid'][i]==[[False,True],[True,False]]
    unresolved={}
    for reflection in (1.,1.-1e-13):
        solution=solve_circuit(feedback(reflection))
        for i,valid in enumerate(solution['valid_bin']):
            assert not valid and solution['rows'][i]['status']=='ill-conditioned'
            assert all(solution[k][i] is None for k in ('s_real','s_imag','phase_valid'))
        unresolved[str(reflection)]=dict(valid=solution['valid_bin'],status=[row['status'] for row in solution['rows']])
    return dict(native_threshold_sensitivity=dict(threshold_power=.99,outcomes=native_qualification,
        scope='Only for exercising weak-channel rejection on actual archived matrices. Physical comparison thresholds and reported strong-channel outcomes are unchanged.'),
        manufactured_null_reflection=dict(phase_valid=line_result['phase_valid'],positive_transfer_phase=True),
        manufactured_feedback=dict(outcomes=unresolved,scope='Analytical repeated-reflection pole; all complex coefficients and phases are missing at singular and near-singular test points.'))


def fresnel(path):
    j=read(path);rows=j['rows'];max_direct=0;wrong_min=np.inf;theory_err=0
    for r in rows:
        n1,n2=(1.,2.) if r['incident_from']=='left' else (2.,1.)
        analytic=(n1-n2)/(n1+n2)*np.exp(2j*(2*np.pi*n1/1.55)*1.)
        signed=complex(*r['signed_MPB_ratio']);direct=complex(*r['native_field_reflection'])
        if abs(complex(*r['analytic'])-analytic)>1e-11:raise ValueError('Fresnel geometry or plane phase mismatch.')
        wrong_min=min(wrong_min,abs(complex(*r['unsigned_MPB_ratio'])-direct));max_direct=max(max_direct,abs(signed-direct))
        if r['resolution']==96:theory_err=max(theory_err,abs(analytic-signed))
    if not j['passed'] or max_direct>3e-6 or wrong_min<.6 or theory_err>.002:raise ValueError('Control failed its physical sign or limit.')
    return dict(new_native_output_sha256=digest(path),retained_native_output=str(path.resolve().relative_to(ROOT)),
                reproduction_script='scripts/check_meep_port_phase.py',source_sha256=digest(ROOT/'scripts/check_meep_port_phase.py'),native_rows=rows,
                worker=j['version'],physical_cases=len(rows),
                true_native_stages=2*len(rows),signed_vs_direct_max=max_direct,unsigned_vs_direct_min=wrong_min,
                finest_max_signed_vs_analytic=theory_err,
                scope='Independent normal-incidence interface illuminated from each side. The signed convention is tested against a point field and the analytic Fresnel reflection, separately from a compact network whose global reflected-mode gauge can cancel in a cascade.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--fresnel',required=True,type=Path);a=p.parse_args()
    result={'schema':1,'native_Fresnel':fresnel(a.fresnel),'polarization':point(),'circuits':circuits(),'adverse_controls':adverse_controls(),
            'scope':'Point Stokes sign comes from the signed oriented real-time ellipse area, and each scalar-port S column uses its own independently signed incident traveling mode. Fields have single-point coherent and fundamental-guided-mode scope respectively.'}
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
