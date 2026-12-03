"""Evaluate all preregistered matched finite-difference, Fresnel, Fourier and Meep spectra."""
import argparse
import json
from pathlib import Path
import numpy as np
from fdfd_native_controls import references
from qualify_periodic_fdfd import PROTOCOL,DIGEST,GRIDS,ROOT,sha,save,load,cases,label,analytic,exterior,fourier

def spectra(data):
    return {k:np.array(data[k]) for k in ('orders','wavelength_um','valid_bin','r','t','power_r','power_t')}


def compare(cfg,a,b,phase_floor=.01):
    if not np.array_equal(a['wavelength_um'],b['wavelength_um']):raise ValueError('Reference wavelengths differ.')
    rows=[];cutoffs=[];unqualified=[];kept=[]
    for i,w in enumerate(a['wavelength_um']):
        if not (a['valid_bin'][i] and b['valid_bin'][i]):
            unqualified.append(float(w));continue
        # Enumerate physically allowed orders independently of the native array bounds.
        mmax=2+int(np.ceil((max(cfg['top_index'],cfg['bottom_index'])+cfg['top_index'])*cfg['period_um']/w))
        orders=np.arange(-mmax,mmax+1);qs,_=exterior(cfg,w,orders)
        for k,q in zip(('r','t'),qs,strict=True):
            if np.any(abs(q)<1e-4):cutoffs.append([float(w),k])
            for m in orders[q.real>1e-4]:
                ids=[np.flatnonzero(s['orders']==m) for s in (a,b)]
                if any(len(j)!=1 for j in ids):raise ValueError(f'Missing native propagating order {m}, {w}, {k}.')
                j=int(ids[0][0]);h=int(ids[1][0]);p=float(a['power_'+k][i,j]);v=float(b['power_'+k][i,h])
                aa=a[k][i,j];bb=b[k][i,h]
                if min(p,v)<0 or not np.isfinite([p,v,aa,bb]).all():raise ValueError('Invalid signed field or power.')
                ph=float(np.angle(aa*bb.conjugate())) if min(p,v)>phase_floor else None
                rows.append([float(w),k,int(m),p-v,ph,float((aa-bb).real),float((aa-bb).imag)])
                if ph is not None:kept.append(abs(ph))
    return {'max_power':max((abs(r[3]) for r in rows),default=None),'max_phase_rad':max(kept,default=None),
            'max_complex':max((abs(complex(*r[5:7])) for r in rows),default=None),'qualified_phases':len(kept),
            'withheld_phases':len(rows)-len(kept),'unqualified_wavelengths_um':unqualified,'near_cutoffs':cutoffs,'rows':rows}


def within(q,power,phase):
    return not q['unqualified_wavelengths_um'] and not q['near_cutoffs'] and q['max_power'] is not None and q['max_power']<=power and q['max_phase_rad'] is not None and q['max_phase_rad']<=phase


def check_flux(cfg,a):
    continuum=[];discrete=[]
    for i,w in enumerate(a['wavelength_um']):
        if not a['valid_bin'][i]:continue
        qs,inc=exterior(cfg,w,a['orders'])
        normal=sum(float(np.sum(q.real/inc*abs(a[k][i])**2)) for k,q in zip(('r','t'),qs,strict=True))
        continuum.append(abs(normal-1));discrete.append(abs(float(np.sum(a['power_r'][i]+a['power_t'][i]))-1))
    return {'maximum_discrete_flux_residual':max(discrete,default=None),'maximum_continuum_flux_residual':max(continuum,default=None)}


def compact_save(path,data):
    if path.exists():
        if load(path)!=data:raise ValueError('Existing qualified receipt has different numeric data.')
    else:
        with path.open('x',encoding='utf-8') as f:json.dump(data,f,allow_nan=False,separators=(',',':'));f.write('\n')


def run(state,output):
    if sha(PROTOCOL)!=DIGEST:raise ValueError('Independent FDFD protocol differs.')
    independent,native=references(state,PROTOCOL);previous={};full={}
    refs={};sweeps={};all_native={};gates={}
    for name,theta,shift,cfg in cases():
        k=label(name,theta,shift,0).rsplit('-nx',1)[0];sweeps[k]=[]
        for n in GRIDS:
            code=label(name,theta,shift,n);folder=state/'native'/code
            r=load(folder/'receipt.json')
            if load(folder/'config.json')!={**cfg,'cells_per_period':n} or sha(folder/'arrays.npz')!=r['arrays_sha256']:raise ValueError('Saved native configuration or data differs.')
            with np.load(folder/'arrays.npz') as data:a=spectra(data)
            all_native[(k,n)]=a
            row={'n':n,'raw_sha256':r['arrays_sha256'],'config_sha256':r['config_sha256'],'seconds':r['diagnostics']['total_seconds'],
                 'max_relative_residual':max((v for v in r['diagnostics']['relative_residual'] if v is not None),default=None),
                 'qualified':a['valid_bin'].tolist(),'reasons':r['diagnostics']['reasons'],**check_flux(cfg,a)}
            gates['discrete_balance_'+code]=bool(a['valid_bin'].all() and row['maximum_discrete_flux_residual']<=1e-8)
            def compare_to(title,ref,power,phase,keep=True):
                q=compare(cfg,a,ref)
                if n==128 and keep:full[k+'_'+title]=q['rows']
                q.pop('rows');q['passes']=within(q,power,phase);row[title]=q;return q
            if n!=GRIDS[0]:
                q=compare_to('mesh',previous[k],.015,.06)
                if n==128:gates[k+'_mesh']=q['passes']
            if name in ('uniform','transparent'):
                q=compare_to('analytic',analytic(cfg,a['orders']),.008,.012)
                i=np.flatnonzero(a['orders']==0).item();mask=a['orders']!=0
                parasitic=float(np.sum(a['power_t'][:,mask]+a['power_r'][:,mask],axis=1).max())
                checks={'nonzero_orders':parasitic,'zero_t_phase_rad':q['max_phase_rad']}
                if name=='uniform':passed=q['max_complex']<=.015 and q['max_power']<=.008 and parasitic<=1e-9
                else:
                    total_refl=float(np.sum(a['power_r'],axis=1).max())
                    checks['total_return']=total_refl;passed=total_refl<=1e-10 and parasitic<=1e-10 and q['max_phase_rad']<=.012
                row['analytic_controls']={**checks,'passes':passed}
                if n==128:gates[k+'_analytic']=bool(passed and not q['unqualified_wavelengths_um'] and not q['near_cutoffs'])
            if name in independent and theta==0 and shift==0.:
                native_spec,flux=independent[name]
                q=compare_to('meep',native_spec,.02,.08)
                sums=np.array([np.sum(a['power_'+c],axis=1) for c in ('r','t')])
                delta=sums-flux;row['meep_integrated_differences_R_T']=delta.tolist()
                ok=bool(q['passes'] and abs(delta).max()<=.02)
                row['meep_gates']={'per_order_power':q['max_power']<=.02,'phase':q['max_phase_rad']<=.08,
                    'integrated_R_T':float(abs(delta).max())<=.02,'passed':ok}
                if n==128:gates[k+'_meep']=ok
            if name=='asymmetric' and shift==0 and theta!=0:
                if k not in refs:
                    l,h=fourier(cfg,31),fourier(cfg,63);v=compare(cfg,l,h);v.pop('rows')
                    refs[k]=(h,v);gates[k+'_fourier_reference']=within(v,.003,.025)
                high,convergence=refs[k]
                q=compare_to('fourier',high,.025,.09)
                row['fourier_reference_h31_h63']=convergence
                if n==128:gates[k+'_oblique']=q['passes'] and gates[k+'_fourier_reference']
            if name=='asymmetric' and shift:
                baseline=all_native[(label(name,theta,0.,0).rsplit('-nx',1)[0],n)]
                translated={**baseline}
                for z in ('r','t'):translated[z]=baseline[z]*np.exp(-2j*np.pi*baseline['orders']*shift)[None,:]
                q=compare_to('translation',translated,1e-8,1e-8)
                passed=q['max_complex']<=1e-8 and q['max_power']<=1e-8
                if n==128:gates[k+'_translation']=passed
            if name in ('uniform','transparent') and theta==25:
                neg=all_native[(label(name,-25,0.,0).rsplit('-nx',1)[0],n)];middle=np.flatnonzero(a['orders']==0).item()
                delta=max(float(abs(a[z][:,middle]-neg[z][:,middle]).max()) for z in ('r','t'))
                row['uniform_opposite_angles_max_complex']=delta
                if n==128:gates[k+'_opposite_angles']=delta<=1e-10
            sweeps[k].append(row);previous[k]=a
    result={'schema':'isophotonix-independent-periodic-fdfd-qualification','version':1,'protocol_sha256':DIGEST,
       'model':'Lossless 2D scalar Ey periodic dielectric cell. Physical continuum admittance in external references, discrete conserved current in measured FDFD powers.',
       'source_sha256':load(state/'native/fdfd-sources.json'),'native_meep':native,'passed_all':all(gates.values()),
       'passed_gates':sum(bool(v) for v in gates.values()),'total_gates':len(gates),'failed_gates':[k for k,v in gates.items() if not v],
       'meshes':sweeps,'fine_signed_columns':['vacuum_wavelength_um','face_r_or_t','signed_order','power_difference_native_minus_reference',
       'wrapped_phase_difference_rad_or_null','real_amplitude_difference','imag_amplitude_difference'],'fine_signed_residuals':full}
    compact_save(output,result)
    print('gates',result['passed_gates'],len(gates),'open:',result['failed_gates'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();run(a.state,a.output)
