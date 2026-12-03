"""Infer circulation by independent electric-only and magnetic-only phase fits on two planes."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_direction import SIDES,WAVELENGTHS
from scripts.loaded_ring_direction_analysis import norm_flux,group_error,regions,stage_data
from scripts.loaded_ring_x_registration import ROOT,digest
from scripts.qualify_loaded_ring_poles import finite_json

GROUPS={'electric':[slice(0,2)],'magnetic':[slice(2,4)],'joint':[slice(0,2),slice(2,4)]}
PROTOCOL=ROOT/'docs/verification/ring-circulation-longitudinal-protocol.json'


def fit_outer(target,forward,backward,group,opposite):
    signed=[norm_flux(forward[1]),norm_flux(backward[1])]
    if not (signed[0]>0>signed[1]):return {'usable':False,'cause':'wrong directional reference sign'}
    basis=np.stack((forward/np.sqrt(signed[0]),backward/np.sqrt(-signed[1])))
    design=[];observation=[]
    for components in GROUPS[group]:
        t=target[[0,2]][:,components].ravel();scale=np.linalg.norm(t)
        if scale<1e-25:return {'usable':False,'cause':'unresolved outer field group'}
        # Each measured group has unit weight over both outer planes, regardless of field units.
        design.append(np.stack([b[[0,2]][:,components].ravel()/scale for b in basis],axis=1))
        observation.append(t/scale)
    solution,_,rank,sv=np.linalg.lstsq(np.concatenate(design),np.concatenate(observation),rcond=1e-13)
    if rank!=2 or min(sv)<max(sv)*1e-12:return {'usable':False,'cause':'outer-plane rank loss'}
    powers=abs(solution)**2
    predicted=np.einsum('b,bixz->ixz',solution,basis[:,1])
    if sum(powers)==0:return {'usable':False,'cause':'no resolved fields'}
    return dict(usable=True,svd_condition=float(max(sv)/min(sv)),opposing_share=powers[opposite]/sum(powers),
                heldout_full_field_RMS=group_error(target[1],predicted))


def summary(values,field):
    v=[row[field] for row in values if row['usable']]
    return [min(v),max(v)] if len(v)==len(values) else [None,None]


def run(data,primary,detailed,output):
    source=json.loads(primary.read_bytes());raw=json.loads(detailed.read_bytes())
    if digest(detailed)!=source['full_diagnostics']['sha256']:raise ValueError('Primary pointwise diagnostic source differs.')
    fields,ids,_=stage_data(data)
    if ids!=source['acquisitions']:raise ValueError('The independent extraction must use the same measured native fields.')
    observations=[];full={}
    for k,w in enumerate(WAVELENGTHS):
        sides={}
        for side in SIDES:
            opposite=int(side=='east');rows=[];nulls=[];share_delta=[];primary_delta=[]
            key=f'{w:.12f}-{side}';original=raw[key]['per_window_and_aperture']
            for crop in (0,4):
                for window in range(3):
                    get=lambda name:regions(fields[name][1],side,crop,window,k)
                    curved=[get(side+'-'+s) for s in ('plus','minus')];straight=[get('straight-'+s) for s in ('plus','minus')]
                    modal=original[str((crop,window))][0]['bend']
                    primary_share=None
                    if modal['usable']:primary_share=modal['power_plus_minus'][opposite]/sum(modal['power_plus_minus'])
                    fits={group:fit_outer(get('ring'),*curved,group,opposite) for group in GROUPS}
                    for i,reference in enumerate(curved):
                        for group in GROUPS:nulls.append(fit_outer(reference,*straight,group,1-i))
                    if fits['electric']['usable'] and fits['magnetic']['usable']:
                        share_delta.append(abs(fits['electric']['opposing_share']-fits['magnetic']['opposing_share']))
                    if fits['joint']['usable'] and primary_share is not None:
                        primary_delta.append(abs(fits['joint']['opposing_share']-primary_share))
                    rows.append(fits)
            allfits=[fit for row in rows for fit in row.values()]
            null_finite=all(v['usable'] for v in nulls);fit_finite=all(v['usable'] for v in allfits)
            gates=dict(both_reference_nulls=null_finite and all(v['opposing_share']<=.0025 and v['svd_condition']<=5 for v in nulls),
                 two_directions_separable=fit_finite and all(v['svd_condition']<=5 for v in allfits),
                 heldout_EH=fit_finite and all(v['heldout_full_field_RMS']<=.17 for v in allfits),
                 E_and_H_share_agree=len(share_delta)==6 and max(share_delta)<=.04,
                 joint_agrees_with_primary=len(primary_delta)==6 and max(primary_delta)<=.015,
                 primary_independently_qualified=source['observations'][k]['sides'][side]['qualified'])
            selection={g:rows[2][g] for g in GROUPS}
            sides[side]=dict(qualified=all(gates.values()),gates=gates,full_aperture_final=selection,
                null_fraction_range=summary(nulls,'opposing_share'),null_condition_range=summary(nulls,'svd_condition'),
                all_device_holdout_range=summary(allfits,'heldout_full_field_RMS'),all_device_condition_range=summary(allfits,'svd_condition'),
                max_E_only_minus_H_only_abs=max(share_delta,default=None),max_joint_minus_flux_form_abs=max(primary_delta,default=None))
            full[key]={'fits_crops_then_windows':rows,'both_curved_references_onto_straights':nulls}
        observations.append(dict(wavelength_nm=w*1000,sides=sides,both_sides_qualified=all(v['qualified'] for v in sides.values())))
    local=data/'independent-longitudinal-fits.json'
    local.write_text(json.dumps(finite_json(full),separators=(',',':'),allow_nan=False)+'\n')
    result=dict(protocol_sha256=digest(PROTOCOL),source_sha256=digest(__file__),primary_receipt_sha256=digest(primary),
        full_diagnostics_sha256=digest(local),full_diagnostics_local=local.name,full_diagnostics_bytes=local.stat().st_size,
        observations=observations,scope='Independent positive-definite longitudinal fits, trained only on the two outer planes. The sign labels and common unit-power scaling are established by the measured independent directions. A fitted case does not supersede a failed primary/null gate.')
    output.write_text(json.dumps(finite_json(result),separators=(',',':'),allow_nan=False)+'\n')
    print('Both sides and all primary gates:',sum(r['both_sides_qualified'] for r in observations),'of',len(observations))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('data','primary','detailed','output'):p.add_argument('--'+flag,type=Path,required=True)
    a=p.parse_args();run(a.data,a.primary,a.detailed,a.output)
