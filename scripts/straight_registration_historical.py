"""Compare four compact FDTD fixtures to archived ring reference runs at the exact Yee registration."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.calibrate_layout_ports3d import frame
from scripts.calibrate_loaded_ring3d import fingerprint
from scripts.curved_ring_coupler import acquire_config, file_sha, tempfile_file
from scripts.straight_registration import PROTOCOL,WAVELENGTHS,configuration,straight_inverse
from scripts.straight_registration_analysis import analyze_stage

BRIDGE_PROTOCOL='docs/verification/straight-registration-historical-protocol.json'
CASES=(('lumerical',24,'x'),('lumerical',24,'y'),('tidy3d',20,'x'),('tidy3d',24,'x'))


def bridge_case(archive,case):
    vendor,mesh,axis=case
    if case not in CASES:
        raise ValueError('Fixture is outside the registered historical control.')
    component=int(axis=='y')
    launch=('bus','leg')[component]
    name=f'{vendor}-r{mesh}-{launch}-reference-{launch}'
    raw=archive/(name+'.json');record=json.loads(raw.read_bytes())
    original=record['config'];geo=original['geometry'];port=original['ports'][0]
    center=geo['bus_center_y_um'] if axis=='x' else -geo['radius_um']
    offset=(center-port['native_um'][1-component])*mesh
    config=configuration(vendor,mesh,axis,0.)
    g=config['geometry'];g['transverse_offset_cells']=offset
    if port['inward_sign']<0:
        for p in config['ports']:
            coordinate=-p['target_um'][component]
            p['target_um']=p['target_um'].copy()
            p['native_um']=p['native_um'].copy()
            p['target_um'][component]=coordinate
            p['native_um'][component]=coordinate
            p['start'][component]=round((coordinate-g['origin_um'][component])*mesh)
            p['inward_sign']=-1
    config['historical_reference_sha256']=file_sha(raw)
    compact_shape=g['shape'].copy();compact_shape[component]=1
    centered=straight_inverse(dict(g,shape=compact_shape),config['role'])
    p=config['ports'][0];start=p['start'].copy();start[component]=0
    sl=tuple(slice(i,i+n) for i,n in zip(start,p['size']))
    signature=fingerprint(frame(centered[(np.array([0,4,8]),*sl)],component))
    if signature!=record['plane_material_hash'][0]:
        raise ValueError('No exact native transverse tensor match with the historical port.')
    return name,record,config


def original_index(archive,name,record,wavelength,fraction):
    path=archive/(name+'.npz')
    if file_sha(path)!=record['arrays_sha256']:
        raise ValueError('Original payload integrity failed.')
    with np.load(path,allow_pickle=False) as data:
        basis=data['basis_wavelengths_um']
        lo=max(0,min(len(basis)-2,np.searchsorted(basis,wavelength,side='right')-1))
        blend=(wavelength-basis[lo])/(basis[lo+1]-basis[lo])
        t=data['time_um_c'];n=int(len(t)*fraction)
        traces=data['projections'][:n]
        projected=(1-blend)*traces[:,:,lo]+blend*traces[:,:,lo+1]
        field=np.einsum('t,tpd->pd',np.exp(2j*np.pi*t[:n]/wavelength),projected)
        mode=float(np.interp(wavelength,basis,data['neff'][0]))
    first,last=record['config']['ports']
    d=first['axis']
    length=abs(last['native_um'][d]-first['native_um'][d])
    channel=int(first['inward_sign']<0)
    ratio=field[1,channel]/field[0,channel]
    phi=np.angle(ratio);prior=2*np.pi*length*mode/wavelength
    phase=phi+2*np.pi*np.rint((prior-phi)/(2*np.pi))
    return dict(n_eff=float(phase*wavelength/(2*np.pi*length)),transfer_power=float(abs(ratio)**2),
                length_um=length,branch_residual_rad=float(phase-prior))


def compare(archive,raw):
    rules=json.loads(Path(PROTOCOL).read_bytes())
    rows=[]
    for case in CASES:
        name,ref,config=bridge_case(archive,case)
        offset=config['geometry']['transverse_offset_cells']
        row=analyze_stage(raw,(*case,offset),1,rules,stem=name,expected=config)
        receipt=json.loads((raw/(name+'.json')).read_bytes())
        exact=receipt['plane_material_hash'][0]==ref['plane_material_hash'][0]
        rows_obs=[];length=row['half_ring_length_um']
        for i,w in enumerate(WAVELENGTHS):
            old=original_index(archive,name,ref,w,1.)
            early=original_index(archive,name,ref,w,.8)
            archived_delta=abs(old['n_eff']-early['n_eff'])*2*np.pi*length/w
            ok=(row['observations'][i]['qualified'] and exact and archived_delta<=.1
                and max(abs(old['transfer_power']-1),abs(early['transfer_power']-1))<=.02
                and max(abs(x['branch_residual_rad']) for x in (old,early))<=np.pi/2)
            delta=row['observations'][i]['n_eff']-old['n_eff']
            error=delta*2*np.pi*length/w
            rows_obs.append(dict(wavelength_um=w,n_eff=row['observations'][i]['n_eff'],archived=old,
                                 archived_temporal_phase_delta_rad=archived_delta,delta_n_eff=delta,
                                 delta_half_ring_phase_rad=error,status=('pass' if abs(error)<=.1 else 'fail')
                                 if ok else 'inconclusive'))
        rows.append(dict(compact=row,archived_json_sha256=file_sha(archive/(name+'.json')),
                         archived_npz_sha256=ref['arrays_sha256'],historical_ports=ref['config']['ports'],
                         archived_grid_shape=ref['performance']['grid_shape'],archived_duration_um_c=ref['config']['duration_um_c'],
                         equal_native_port_tensor=exact,source_profile_sha256_equal=
                         receipt['source_profile_hash']==ref['source_profile_hash'],
                         source_material_sha256_equal=receipt['source_material_hash']==ref['source_material_hash'],
                         observations=rows_obs))
    return dict(schema=1,protocol_sha256=file_sha(Path(BRIDGE_PROTOCOL)),cases=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--raw',required=True,type=Path)
    parser.add_argument('--acquire',nargs=3,metavar=('VENDOR','MESH','AXIS'))
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.acquire:
        vendor,mesh,axis=args.acquire
        name,_,config=bridge_case(args.archive,(vendor,int(mesh),axis))
        record=acquire_config(config,name,args.raw,straight_inverse,extra_sources=(
            PROTOCOL,'scripts/straight_registration.py',BRIDGE_PROTOCOL,'scripts/straight_registration_historical.py'))
        print(record['performance']['acquisition_id'],record['performance']['cuda_event_elapsed_seconds'],flush=True)
    elif args.output:
        result=compare(args.archive,args.raw)
        with tempfile_file(args.output,'w') as out:
            json.dump(result,out,separators=(',',':'),allow_nan=False)
            out.write('\n')
    else:
        parser.error('Pass --acquire VENDOR MESH AXIS or --output PATH.')
