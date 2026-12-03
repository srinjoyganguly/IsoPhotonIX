"""Audit the registered high-mesh branch, preserving previous finite-strip results."""
import argparse
from pathlib import Path

import numpy as np
from analyze_periodic_fdfd import compact_save
from analyze_strip_vector_modes import field_audit
from qualify_strip_vector_modes import ROOT, PROTOCOL, load, sha, refinement_cases


def compare_operator(a,b,eps_clad,eps_core):
    rotated=b.T
    delta=abs(a-rotated)
    uniform=lambda x: (abs(x-eps_core)<=1e-7)|(abs(x-eps_clad)<=1e-7)
    bulk=uniform(a)&uniform(rotated)
    return {'nodes':a.size,'boundary_or_unmatched_bulk_nodes':int((~bulk).sum()),
            'differing_nodes':int((delta>1e-8).sum()),'differing_fraction':float(np.mean(delta>1e-8)),
            'max_absolute':float(delta.max()),'relative_L2':float(np.linalg.norm(a-rotated)/np.linalg.norm(a)),
            'bulk_max_absolute':float(delta[bulk].max()),'interface_max_absolute':float(delta[~bulk].max()) if (~bulk).any() else None}


def run(state,out):
    reg=PROTOCOL.with_name('strip-vector-modes-refinement-protocol.json')
    if sha(reg)!='e68a3803343631c69cc6a6dab3ef553911ec303c315a1d1cd09cda9ccdb52e2b':
        raise ValueError('The transverse refinement registration changed.')
    previous=load(ROOT/'docs/verification/strip-vector-modes.json')
    hist=load(ROOT/'docs/verification/strip-mode-area-refinement.json')['summary']
    cases={};checks={};comparisons={}
    def output(name):
        return state/'runs'/load(state/(name+'.json'))['job']
    for name,_,_,_,_,_ in refinement_cases():
        folder=output(name);meta=load(folder/'metadata.json')
        with np.load(folder/'arrays.npz') as a:
            audit,ok=field_audit(a,meta)
        checks[name+'-raw-Maxwell-power']=ok;checks[name+'-mode-qualification']=meta['metrics']['qualified']
        cases[name]={'job':folder.name,'arrays_sha256':sha(folder/'arrays.npz'),'implementation_sha256':sha(folder/'implementation.zip'),
                     'config_sha256':sha(folder/'config.json'),'metrics':meta['metrics'],'independent':audit,'timings':meta['timings']}
    for i,(fam,other) in enumerate((('quasi-TE','quasi-TM'),('quasi-TM','quasi-TE'))):
        prev=previous['cases'][fam+'-r96']['native_metrics']
        for scale in (128,160):
            key=f'{fam}-r{scale}';m=cases[key]['metrics'];dn=prev['n_eff']/m['n_eff']-1;da=prev['mode_area_um2']/m['mode_area_um2']-1
            comparisons[key+'-adjacent']={'signed_coarse_minus_fine_neff_relative':dn,'signed_coarse_minus_fine_area_relative':da}
            checks[key+'-adjacent-neff']=abs(dn)<=.005;checks[key+'-adjacent-area']=abs(da)<=.01
            prev=m
        for source,ns,areas in (('Tidy3D-published',[2.44624476,1.7895686],[.19145485,.35608204]),
                                ('Tidy3D-local-r150',hist['neff_real'][-1],hist['area_um2'][-1])):
            key=f'{fam}-{source}';dn=prev['n_eff']/ns[i]-1;da=prev['mode_area_um2']/areas[i]-1
            comparisons[key]={'signed_neff_relative':dn,'signed_area_relative':da}
            checks[key+'-neff']=abs(dn)<=.01;checks[key+'-area']=abs(da)<=.01
        for mesh in (48,160):
            name=f'{fam}-r{mesh}';swap=f'{other}-r{mesh}-swapped'
            one,two=output(name),output(swap);one_meta,two_meta=[load(p/'metadata.json') for p in (one,two)]
            with np.load(one/'arrays.npz') as a,np.load(two/'arrays.npz') as b:
                record=compare_operator(a['epsilon'],b['epsilon'],2.1249983698346497,12.075663669334666)
                x=np.sum(abs(a['electric'])**2,axis=0);y=np.sum(abs(b['electric'])**2,axis=0).T
                record['normalized_intensity_overlap']=float(np.vdot(x,y).real/(np.linalg.norm(x)*np.linalg.norm(y)))
            u,v=one_meta['metrics'],two_meta['metrics']
            dn=u['n_eff']/v['n_eff']-1;da=u['mode_area_um2']/v['mode_area_um2']-1
            record.update(signed_neff_relative=dn,signed_area_relative=da)
            comparisons[name+'-rotated-operator']=record
            if mesh==160:
                checks[name+'-rotated-index']=abs(dn)<=1e-6
                checks[name+'-rotated-area']=abs(da)<=1e-5
                checks[name+'-rotated-overlap']=record['normalized_intensity_overlap']>=.999
    report={'schema':'isophotonix-strip-vector-mode-refinement','version':1,'preregistration_sha256':sha(reg),
            'earlier_receipt_sha256':sha(ROOT/'docs/verification/strip-vector-modes.json'),'cases':cases,'comparisons':comparisons,
            'checks':checks,'open':[k for k,v in checks.items() if not v]}
    compact_save(out,report);print('open',report['open'],'comparisons',comparisons)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.state,args.output)
