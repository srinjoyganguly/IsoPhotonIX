"""Evaluate the two registered mesh increments and the independently retained Meep mesh sensitivity."""
import argparse
from pathlib import Path
import numpy as np
from analyze_periodic_fdfd import compare,within,spectra,check_flux,compact_save
from fdfd_native_controls import references,native_spectrum,historic
from qualify_periodic_fdfd import PROTOCOL,ROOT,sha,load,cases,label

REFINEMENT=PROTOCOL.with_name('fdfd-periodic-refinement-protocol.json')


def transformed(a,shift):
    result={**a}
    for k in ('r','t'):result[k]=a[k]*np.exp(-2j*np.pi*a['orders']*shift)
    return result


def run(state,output):
    if sha(REFINEMENT)!='337e75861af82c5eeaa758bd777e2ebbf3d395a4d93587a92b3b920af055a5b4':raise ValueError('Refinement registration differs.')
    independent,records=references(state,PROTOCOL)
    data={};native_sensitivity={};checks={};baseline={}
    for name,theta,shift,cfg in cases():
        if name not in independent or theta:continue
        desc=name+('-translated' if shift else '')
        ref,flux=independent[name]
        if shift:ref=transformed(ref,shift)
        if not shift:
            if name=='asymmetric':
                folder=state/'meep/primary'
                coarse=load(folder/'fdfd-asymmetric-nx64.json');fine=load(folder/'fdfd-asymmetric-nx128.json')
            else:
                _,coarse=historic(128);_,fine=historic(256)
            sense=compare(cfg,native_spectrum(fine),native_spectrum(coarse))
            native_sensitivity[name]={'coarse':coarse['cells_per_period'],'fine':fine['cells_per_period'],'order_check':sense,
                'flux_difference_R':(np.array(fine['flux_R'])-coarse['flux_R']).tolist(),
                'flux_difference_T':(np.array(fine['flux_T'])-coarse['flux_T']).tolist(),
                'time_window_drift':{str(d['cells_per_period']):{role:val['dft_drift'] for role,val in d['stages'].items()} for d in (coarse,fine)}}
        previous=None;rows=[]
        for n in (128,160,192):
            folder=state/'native'/label(name,theta,shift,n);receipt=load(folder/'receipt.json')
            if sha(folder/'arrays.npz')!=receipt['arrays_sha256'] or load(folder/'config.json')!={**cfg,'cells_per_period':n}:raise ValueError('Refinement source configuration or arrays differ.')
            with np.load(folder/'arrays.npz',allow_pickle=False) as f:a=spectra(f)
            obs=compare(cfg,a,ref)
            sums=np.array([a['power_'+k].sum(axis=1) for k in ('r','t')])
            signed_flux=sums-flux
            q=check_flux(cfg,a)
            row={'n':n,'raw_sha256':receipt['arrays_sha256'],'wall_seconds':receipt['diagnostics']['total_seconds'],'valid_bin':a['valid_bin'].tolist(),
                'meep_reference':'Original directly measured complex reference.' if not shift else 'Original native measurement transformed analytically by the known translation.',
                'vs_meep':obs,'integrated_differences_R_T':signed_flux.tolist(),'native_flux':q}
            if previous is not None:
                prev=compare(cfg,a,previous)
                row['vs_prior_mesh']=prev
                checks[f'{desc}_Nx{n}_mesh']=within(prev,.015,.06)
                checks[f'{desc}_Nx{n}_native']=within(obs,.02,.08) and float(abs(signed_flux).max())<=.02
                checks[f'{desc}_Nx{n}_discrete_flux']=q['maximum_discrete_flux_residual']<=1e-8
            if shift:
                t=compare(cfg,a,transformed(baseline[(name,n)],shift))
                row['max_native_shifted_complex_difference']=t['max_complex']
                row['max_native_shifted_power_difference']=t['max_power']
                if previous is not None:checks[f'{desc}_Nx{n}_signed_translation']=t['max_complex']<=1e-8 and t['max_power']<=1e-8
            else:baseline[(name,n)]=a
            previous=a;rows.append(row)
        data[desc]=rows
    outcome={'schema':'isophotonix-periodic-fdfd-independent-refinement','version':1,'protocol_sha256':sha(REFINEMENT),
          'primary_protocol_sha256':sha(PROTOCOL),'added_mesh_checks':checks,'passed_all_added_checks':all(checks.values()),
          'native_source_sha256':load(state/'native/fdfd-sources.json'),'independent_native_mesh_sensitivity':native_sensitivity,
          'native_receiver_identities':{k:v['raw_receiver_sha256'] for k,v in records.items()},'cases':data,
          'row_columns':['vacuum_wavelength_um','face_r_or_t','signed_order','candidate_minus_reference_power','candidate_minus_reference_wrapped_phase_rad_or_null','real_complex_amplitude_difference','imaginary_complex_amplitude_difference'],
          'limits':'Two consecutive step differences quantify sensitivity to the two specified grid increments. Actual Meep coarse-to-fine shifts are independently measured. Neither is a rigorous continuum uncertainty interval.'}
    compact_save(output,outcome)
    print(sum(checks.values()),'of',len(checks),'additional checks passed')
    for k,v in native_sensitivity.items():print(k,'Meep successive mesh max ΔP/Δφ',v['order_check']['max_power'],v['order_check']['max_phase_rad'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();run(a.state,a.output)
