"""Independently audit finite-width MPB fields, power, dispersion, domain, symmetry and published references."""
import argparse
from pathlib import Path

import numpy as np
from qualify_strip_vector_modes import ROOT,PROTOCOL,DIGEST,cases,load,sha
from analyze_periodic_fdfd import compact_save


def field_audit(archive,meta):
    e,h,d=[np.asarray(archive[k]) for k in ('electric','magnetic','displacement')]
    y,z=archive['y_um'],archive['z_um']
    dy,dz=y[1]-y[0],z[1]-z[0]
    area=dy*dz
    power=.5*(e[1]*h[2].conj()-e[2]*h[1].conj()).real
    density=np.einsum('ayz,ayz->yz',e.conj(),e).real
    energy=.25*(np.einsum('ayz,ayz->yz',e.conj(),d).real+np.einsum('ayz,ayz->yz',h.conj(),h).real)
    sample_area=area*float(density.sum())**2/float(np.sum(density*density))
    p=meta['metrics'];beta=p['beta_rad_per_um'];omega=2*np.pi*p['frequency_per_um']
    ky=2*np.pi*np.fft.fftfreq(len(y),dy)[:,None];kz=2*np.pi*np.fft.fftfreq(len(z),dz)[None,:]
    # Use only comfortably resolved periodic Fourier harmonics; omit Nyquist derivatives.
    eligible=(abs(ky)<=2*np.pi*len(y)/(4*dy*len(y))+1e-10)&(abs(kz)<=2*np.pi*len(z)/(4*dz*len(z))+1e-10)
    ef,hf,df=[np.fft.fft2(v,axes=(-2,-1)) for v in (e,h,d)]
    def cross(v):
        return np.stack([ky*v[2]-kz*v[1],kz*v[0]-beta*v[2],beta*v[1]-ky*v[0]])
    def relative(value, reference):
        return float(np.linalg.norm((value-reference)[:,eligible])/np.linalg.norm(reference[:,eligible]))
    d_error=relative(cross(hf),-omega*df)
    h_error=relative(cross(ef),omega*hf)
    h_div=float(np.linalg.norm((beta*hf[0]+ky*hf[1]+kz*hf[2])[eligible])/(beta*np.linalg.norm(hf[:,eligible])))
    reconstructed={
        'unit_forward_power':float(area*power.sum()),'pointwise_power_max_error':float(abs(power-archive['power_x']).max()),
        'mode_area_um2':sample_area,'total_native_energy':float(area*energy.sum()),
        'nondispersive_energy_over_peak_area_um2':float(area*energy.sum()/energy.max()),
        'electric_fraction':(np.sum(abs(e)**2,axis=(1,2))/density.sum()).tolist(),
        'low_harmonics_curl_H_vs_D_relative_L2':d_error,
        'low_harmonics_curl_E_vs_H_relative_L2_diagnostic':h_error,'low_harmonics_div_H_relative_L2':h_div,
    }
    ok=(abs(reconstructed['unit_forward_power']-1)<1e-10 and reconstructed['pointwise_power_max_error']<1e-10
        and abs(sample_area/p['mode_area_um2']-1)<1e-10 and d_error<=1e-5 and h_div<=1e-5
        and np.allclose(reconstructed['electric_fraction'],p['electric_component_fraction'],rtol=0,atol=1e-12))
    return reconstructed,bool(ok)


def run(state,out):
    if sha(PROTOCOL)!=DIGEST:raise ValueError('Strip-mode registration differs.')
    initials={};checks={};data={};comparisons={};records={}
    for name,family,r,span,w,h in cases():
        job=load(state/(name+'.json'))['job'];folder=state/'runs'/job
        meta=load(folder/'metadata.json');cfg=load(folder/'config.json')
        if cfg!=meta['config'] or cfg['family']!=family or cfg['resolution']!=r:
            raise ValueError('Requested and resolved optical project differ.')
        metrics=meta['metrics']
        with np.load(folder/'arrays.npz',allow_pickle=False) as ar:
            rec,ok=field_audit(ar,meta)
            if r==48:
                e=ar['electric'];initials[name]=np.sum(abs(e)**2,axis=0)
        checks[name+'-native-archive-Maxwell']=ok
        if name.endswith('short-window'):
            checks[name+'-negative-properly-withheld']=('low_supercell_edge_intensity' in metrics['qualification_reasons'] and not metrics['qualified'])
        else:
            checks[name+'-single-grid-qualification']=metrics['qualified']
        data[name]=metrics
        records[name]={'native_job':job,'arrays_sha256':sha(folder/'arrays.npz'),'config_sha256':sha(folder/'config.json'),
                       'implementation_sha256':sha(folder/'implementation.zip'),'project_sha256':sha(folder/'project.json'),
                       'grid_shape_yz':meta['grid_shape_yz'],'timings':meta['timings'],'versions':meta['versions'],
                       'native_metrics':metrics,'independent':rec}
    history=ROOT/'docs/verification/strip-mode-area-refinement.json'
    local=load(history)['summary']
    for i,(fam,other) in enumerate((('quasi-TE','quasi-TM'),('quasi-TM','quasi-TE'))):
        def delta(a,b,k):
            return float((a[k]-b[k])/b[k])
        for coarse,fine,key,gates in [(48,64,'r48_to_r64',(.005,.01)),(64,96,'r64_to_r96',(.005,.01)),(64,'64-wide','domain',(.002,.005))]:
            a=data[f'{fam}-r{coarse}'];b=data[f'{fam}-r{fine}']
            key=fam+'-'+key
            vn=delta(a,b,'n_eff');va=delta(a,b,'mode_area_um2')
            comparisons[key]={'signed_coarse_minus_fine_neff_relative':vn,'signed_coarse_minus_fine_area_relative':va}
            checks[key+'-index']=abs(vn)<=gates[0];checks[key+'-area']=abs(va)<=gates[1]
        ref=data[f'{fam}-r48'];swapped=data[f'{other}-r48-swapped']
        intensity=initials[f'{fam}-r48'];transposed=initials[f'{other}-r48-swapped'].T
        overlap=float(np.vdot(intensity,transposed).real/(np.linalg.norm(intensity)*np.linalg.norm(transposed)))
        vn=delta(ref,swapped,'n_eff');va=delta(ref,swapped,'mode_area_um2')
        comparisons[fam+'-swapped_axes']={'neff_relative':vn,'area_relative':va,'intensity_overlap':overlap}
        checks[fam+'-swapped_axes']=abs(vn)<=1e-6 and abs(va)<=1e-5 and overlap>=.999
        for vendor,ns,areas in (('Tidy3D-published',[2.44624476,1.7895686],[.19145485,.35608204]),
                                ('Tidy3D-local-r150',local['neff_real'][-1],local['area_um2'][-1])):
            latest=data[f'{fam}-r96'];vn=latest['n_eff']/ns[i]-1;va=latest['mode_area_um2']/areas[i]-1
            comparisons[fam+'-'+vendor]={'reference_neff':ns[i],'reference_area_um2':areas[i],
                'signed_relative_neff_difference':vn,'signed_relative_area_difference':va}
            checks[fam+'-'+vendor+'-index']=abs(vn)<=.01;checks[fam+'-'+vendor+'-area']=abs(va)<=.01
    compact_save(out,{'schema':'isophotonix-full-vector-strip-modes-qualification','version':1,'preregistration_sha256':DIGEST,
        'local_tidy3d_receipt_sha256':sha(history),'cases':records,'checks':checks,'comparisons':comparisons,
        'open':[k for k,v in checks.items() if not v]})
    print('open', [k for k,v in checks.items() if not v], 'comparisons',comparisons)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.state,args.output)
