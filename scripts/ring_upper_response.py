"""Five native probes of the embedded upper half of the continuous two-bus ring."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.loaded_ring_direction import SurfaceDFT,configuration as observer_configuration,material as original_material
from scripts.loaded_ring_x_registration import digest
from scripts.reciprocal_ring_wall import reciprocal_links

PROTOCOL=Path('docs/verification/ring-upper-response-protocol.json')
ORDER=('dual-right','bare-left','bare-right','dual-notch-left','bare-notch-left')
SOURCES=('scripts/ring_upper_response.py','scripts/loaded_ring_direction.py','scripts/loaded_ring_x_registration.py',str(PROTOCOL))


def configuration(case):
    if case not in ORDER:raise ValueError('Unregistered upper-ring case.')
    cfg=observer_configuration('ring')
    cfg['study']='embedded-upper-ring-response'
    cfg['upper_response_case']=case
    cfg['upper_protocol_sha256']=digest(PROTOCOL)
    g=cfg['geometry'];g['upper_bus_absent']=case.startswith('bare');g['remote_lower_notch']='notch' in case
    right=case.endswith('right');ports=cfg['ports']
    order=([1,0] if right else [0,1])+([] if g['upper_bus_absent'] else [2,3])
    roles=['in_left','lower_other','upper_left','upper_right']
    cfg['ports']=[dict(ports[j],name=roles[i],inward_sign=1 if j in (0,2) else -1) for i,j in enumerate(order)]
    cfg['source_grid_start']=[(g['shape'][0]-g['source_x']) if right else g['source_x'],*g['ports'][0][1:]]
    return cfg


def cell_axes(g,row):
    nx,ny,_=g['shape']
    # Twice the native horizontal coordinates in cell units, including the actual Yee row.
    return 2*np.arange(nx)-nx+int(row//3==0),2*np.arange(ny)-ny+int(row//3==1)


def change_support(g,row):
    x,y=cell_axes(g,row);scale=2*g['resolution']
    upper=y>=round(3.35*scale)
    notch=((x>=round(2.05*scale))&(x<round(2.35*scale)))[:,None]&((y>=round(-2.60*scale))&(y<round(-1.80*scale)))[None,:]
    return upper,notch


def material(g,role):
    a=original_material(g,role)
    background=a[:,0,g['shape'][1]//2,:].copy()
    for row in range(9):
        upper,notch=change_support(g,row)
        if g.get('upper_bus_absent'):a[row][:,upper,:]=background[row]
        if g.get('remote_lower_notch'):a[row][notch]=background[row]
    return a


def certify(output):
    from scripts import calibrate_loaded_ring3d as ring
    from scripts.ring_wall_tensor import wall_inverse
    from scripts.calibrate_loaded_ring3d import fingerprint
    parent=json.loads(Path('docs/verification/loaded-ring-direction-geometry.json').read_bytes())
    base_cfg=observer_configuration('ring');g=base_cfg['geometry']
    a=original_material(g,'coupler')
    if fingerprint(a)!=parent['native_full_tensor_sha256']:raise ValueError('Original physical ring changed.')
    layer=dict(g,bus_y_um=1000.)
    independent=wall_inverse(layer,False,ring.disk_fractions,ring.lateral_fraction,ring.permittivity)
    native_links=reciprocal_links(a,1/g['silicon_index']**2,1/g['top_index']**2)[0]
    mid=g['shape'][1]//2;upper_hashes={};results={}
    for case in ('dual-right','bare-left','dual-notch-left','bare-notch-left'):
        cfg=configuration(case);baseline=cfg['geometry'];b=material(baseline,'coupler')
        upper=baseline['upper_bus_absent'];notch=baseline['remote_lower_notch']
        bk=reciprocal_links(b,1/g['silicon_index']**2,1/g['top_index']**2)[0]
        cells=0;notch_cells=0;upper_cells=0
        for row in range(9):
            strip,patch=change_support(g,row)
            changed=np.any(a[row]!=b[row],axis=-1)
            if np.any(changed&~((upper&strip[None,:])|(notch&patch))):raise ValueError('Material changed outside its registered intervention.')
            cells+=np.count_nonzero(changed);notch_cells+=np.count_nonzero(changed&patch);upper_cells+=np.count_nonzero(changed&strip[None,:])
        if bool(notch_cells)!=notch or bool(upper_cells)!=upper:raise ValueError('Expected nonempty change support.')
        if upper and not np.array_equal(b[:,:,mid:],independent[:,:,mid:]):raise ValueError('The upper bare arc differs from an independent complete no-bus build.')
        tensor=fingerprint(b[:,:,mid-1:]);links=fingerprint(bk[:,:,mid-1:])
        if upper not in upper_hashes:upper_hashes[upper]=(tensor,links)
        if upper_hashes[upper]!=(tensor,links):raise ValueError('The holdout changed its own upper operator.')
        ap=cfg['observer_ports'];source_and_ports=base_cfg['ports'][:2]+[dict(start=cfg['source_grid_start'],size=cfg['ports'][0]['size'])]
        for target in ap+source_and_ports:
            sl=(slice(None),*(slice(i-1,i+n+1) for i,n in zip(target['start'],target['size'])))
            if not np.array_equal(a[sl],b[sl]) or not np.array_equal(native_links[sl],bk[sl]):raise ValueError('A curved or lower straight port halo changed.')
        # A reciprocal x-y link joins two nearest edges. Widen the regional support by one cell.
        union=np.zeros(a.shape[1:3],bool)
        for row in range(9):
            strip,patch=change_support(g,row);union|=(upper&strip[None,:])|(notch&patch)
        halo=union.copy()
        for dx in (-1,0,1):
            for dy in (-1,0,1):halo|=np.roll(union,(dx,dy),axis=(0,1))
        if any(np.any(np.any(x!=y,axis=-1)&~halo) for x,y in zip(native_links,bk)):raise ValueError('Reciprocal changes escaped local support.')
        results[case]=dict(material_sha256=fingerprint(b),links_sha256=fingerprint(bk),upper_tensor_sha256=tensor,upper_links_sha256=links,
             changed_row_xy_locations=int(cells),changed_upper_bus_locations=int(upper_cells),changed_lower_notch_locations=int(notch_cells),
             same_tangent_and_lower_port_halos=True,upper_matches_requested_guide=True)
    results['bare-right']=results['bare-left']
    output.write_text(json.dumps(dict(protocol_sha256=digest(PROTOCOL),parent_geometry_sha256=digest('docs/verification/loaded-ring-direction-geometry.json'),
            cells=int(np.prod(g['shape'])),original_material_sha256=fingerprint(a),cases=results,qualified=True),indent=2)+'\n')


def acquire(case,data,certificate):
    from scripts.curved_ring_coupler import acquire_config,tempfile_file
    from scripts.profile_ring_wall_memory import memory
    from scripts.calibrate_loaded_ring3d import fingerprint
    cfg=configuration(case);g=cfg['geometry'];known=json.loads(certificate.read_bytes())
    if not known['qualified'] or known['protocol_sha256']!=digest(PROTOCOL):raise ValueError('Geometry certificate is missing or inconsistent.')
    begin=time.monotonic();pre=dict(zip(('used','free','total'),memory()))
    if pre['free']<6204:raise MemoryError('Insufficient free GPU memory for the registered full device.')
    def waveform(native,_):
        return {k:fingerprint(np.asarray(getattr(native,'_'+k))) for k in ('E','H','time_offset_E','time_offset_H')}
    observer=SurfaceDFT(cfg['observer_ports'],origin=g['origin_um'],dx=1/g['resolution'])
    try:
        m=acquire_config(cfg,case,data,material,extra_sources=SOURCES,field_observer=observer,waveform_probe=waveform)
        if m['material_sha256']!=known['cases'][case]['material_sha256']:raise ValueError('Acquisition material differs from signed certificate.')
        if m['performance']['cuda_event_elapsed_seconds'] is None or m['performance']['steps']!=111966:raise ValueError('Wrong native stepping or timing.')
    except Exception as e:
        err=data/(case+'-'+str(time.time_ns())+'.error.json')
        err.write_text(json.dumps(dict(case=case,reason=str(e),pre_run_MiB=pre,elapsed_wall_s=time.monotonic()-begin)));raise
    resource=data/(case+'-resource.json')
    if not resource.exists():
        with tempfile_file(resource,'w') as f:json.dump(dict(case=case,stage_sha256=digest(data/(case+'.json')),
            geometry_certificate_sha256=digest(certificate),pre_run_MiB=pre,post_run_MiB=dict(zip(('used','free','total'),memory())),
            worker_wall_s=time.monotonic()-begin),f,indent=2)
    print(case,m['performance']['cuda_event_elapsed_seconds'],m['performance']['steps'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('task',choices=('certificate','acquire'))
    p.add_argument('--certificate',required=True,type=Path);p.add_argument('--case',choices=ORDER);p.add_argument('--data',type=Path)
    a=p.parse_args()
    if a.task=='certificate':certify(a.certificate)
    else:acquire(a.case,a.data,a.certificate)
