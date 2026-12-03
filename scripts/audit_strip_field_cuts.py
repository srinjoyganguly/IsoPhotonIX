"""Check publicly exposed full-resolution cuts against independently indexed native MPB phasors."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from qualify_fabricated_circuit import ROOT, freeze
REGISTRATION=ROOT/'docs/verification/strip-vector-cut-audit-protocol.json'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def acquire(state):
    state.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(freeze(state)))
    os.environ.update(ISOPHOTONIX_DATA_DIR=str(state),MPB_PYTHON=str(ROOT/'.local/meep-conda/bin/python'))
    from backend.app import app, manager
    from backend.project import normalize_project
    from backend.strip_modes import strip_project
    from fastapi.testclient import TestClient
    if manager.directory.resolve()!=state/'runs':
        raise ValueError('Select a private verification store.')
    project_file=state/'rectangular-project.json'
    if not project_file.exists():
        config=strip_project(family='quasi-TE',resolution=96).compile().model_dump()
        config['geometry']['domain'].update(y=4.375,z=2.75)
        project_file.write_text(json.dumps(normalize_project(config).model_dump(),indent=2)+'\n')
    project=read(project_file)
    study=project['studies'][0]['id']
    marker=state/'rectangular.json'
    with TestClient(app) as client:
        if not marker.exists():
            reply=client.post('/api/projects/'+study+'/jobs',json=project)
            reply.raise_for_status()
            marker.write_text(json.dumps({'job':reply.json()['id']})+'\n')
        job=read(marker)['job']
        for _ in range(600):
            status=client.get('/api/jobs/'+job).json()
            if status['status']=='completed':
                return
            if status['status'] not in ('running','queued'):
                raise ValueError(status.get('error'))
            time.sleep(.5)
    raise TimeoutError(job)


def independent(raw, quantity):
    """Get the unaltered per-site value and support mask before sampling the image or line."""
    if quantity=='epsilon':
        data=raw['epsilon']
        return data,np.ones_like(data,dtype=bool)
    if quantity=='intensity':
        data=sum(np.square(np.abs(v)) for v in raw['electric'])
        return data,np.ones_like(data,dtype=bool)
    if quantity=='power_x':
        e,h=raw['electric'],raw['magnetic']
        data=(e[1]*h[2].conjugate()-e[2]*h[1].conjugate()).real*.5
        return data,np.ones_like(data,dtype=bool)
    component,part=quantity.split('_')
    vector=raw[{'E':'electric','D':'displacement','H':'magnetic'}[component[0]]]
    component=vector['xyz'.index(component[1])]
    if part=='phase':
        peak=np.hypot.reduce(np.abs(vector),axis=0).max()
        return np.arctan2(component.imag,component.real),np.abs(component)>1.e-4*peak
    value={'real':component.real,'imag':component.imag,'abs':abs(component)}[part]
    return value,np.ones_like(value,dtype=bool)


def compare(shown, expected, mask, is_phase):
    presented=np.asarray(shown,dtype=object)
    assert presented.shape==expected.shape
    active=presented!=None
    np.testing.assert_array_equal(active,mask)
    difference=presented[mask].astype(float)-expected[mask]
    if is_phase:
        difference=np.arctan2(np.sin(difference),np.cos(difference))
    maximum=float(abs(difference).max(initial=0.))
    assert maximum<1.e-12
    return maximum


def case(folder):
    from backend.strip_mode_results import response,native_cut,cut_csv,CutCoordinateError
    config=read(folder/'config.json')
    meta=read(folder/'metadata.json')
    with np.load(folder/'arrays.npz',allow_pickle=False) as native:
        raw={key:native[key] for key in native}
    y,z=(raw[key+'_um'] for key in 'yz')
    shape=tuple(raw['epsilon'].shape)
    assert shape==(len(y),len(z))
    record={'job_id':folder.name,'native_grid_yz':shape,'family':config['family'],
            'resolution':config['resolution'],'native_seconds':meta['timings']['native_solve_s'],
            'array_sha256':sha(folder/'arrays.npz'),'checks':{},'quantities':{}}
    checks=record['checks']
    def nearest(axis,position):
        # Independent sorted-coordinate search, selecting the lower site on an exact tie.
        right=np.searchsorted(axis,position)
        possible=[i for i in (int(right)-1,int(right)) if 0<=i<len(axis)]
        return min(possible,key=lambda i:abs(axis[i]-position))
    core=raw['epsilon'][nearest(y,.18),nearest(z,.015)]
    clad=raw['epsilon'][nearest(y,.015),nearest(z,.18)]
    solid=config['geometry']['objects'][0]
    assert abs(core-solid['refractive_index']**2)<1e-5 and abs(clad-config['cladding_index']**2)<1e-5
    checks['independent_asymmetric_dielectric_locations']={'y_018_z_0015':float(core),'y_0015_z_018':float(clad)}
    record['fixed_planes']={}
    record['dominant_component']='Ey' if config['family']=='quasi-TE' else 'Ez'
    anchor=tuple(meta['metrics']['anchor_yz_index'])
    dominant=raw['electric']['xyz'.index(record['dominant_component'][1])][anchor]
    assert dominant.real>0 and abs(dominant.imag)<1e-12*abs(dominant) and abs(dominant)>=np.max(abs(raw['electric']['xyz'.index(record['dominant_component'][1])]))*(1.-1e-12)
    checks['shared_positive_real_electric_gauge_rad']=float(np.arctan2(dominant.imag,dominant.real))
    for quantity in ('epsilon','intensity','power_x','Ez_real','Hx_imag','Dz_abs','Ex_phase','Hy_phase','Dy_phase'):
        values,mask=independent(raw,quantity)
        phase=quantity.endswith('_phase')
        view=response(folder,config,quantity)
        ys,zs=map(np.asarray,(view['y_um'],view['z_um']))
        yi,zi=np.searchsorted(y,ys),np.searchsorted(z,zs)
        np.testing.assert_array_equal(ys,y[yi]);np.testing.assert_array_equal(zs,z[zi])
        expected_y=np.arange(0,len(y),math.ceil(len(y)/192))
        expected_z=np.arange(0,len(z),math.ceil(len(z)/192))
        np.testing.assert_array_equal(yi,expected_y);np.testing.assert_array_equal(zi,expected_z)
        assert view['display_order']=='z,y'
        record['display_stride_yz']=view['display_stride']
        record['display_shape_zy']=[len(zs),len(ys)]
        max_map=compare(view['field'],values[np.ix_(yi,zi)].T,mask[np.ix_(yi,zi)].T,phase)
        if phase:
            assert int(mask.sum())==view['phase_support']['resolved_nodes'] and mask.size==view['phase_support']['total_nodes']
        cuts={}
        for axis,fixed,coords,shown in [('y',z,y,zs),('z',y,z,ys)]:
            # Pick the first native site past a physical off-centre point that the image omits.
            start=nearest(fixed,.025 if axis=='y' else -.055)
            idx=next(i for i in range(start,len(fixed)-1) if fixed[i] not in shown)
            request=float(fixed[idx]+.21*(fixed[idx+1]-fixed[idx]))
            best=nearest(fixed,request)
            assert idx==best and request!=fixed[best]
            response_cut=native_cut(folder,config,quantity,axis,request)
            assert (response_cut['requested_um']==request and response_cut['sampled_um']==float(fixed[best])
                    and response_cut['axis']==axis and response_cut['fixed_axis']==('z' if axis=='y' else 'y'))
            record['fixed_planes'][axis]={'requested_um':request,'sampled_um':float(fixed[idx]),'native_samples':len(coords)}
            expected_units=('rad' if phase else 'dimensionless' if quantity=='epsilon' else
                            'normalized power/um^2' if quantity=='power_x' else 'unit-forward-power normalization')
            assert response_cut['unit']==expected_units
            np.testing.assert_array_equal(response_cut['coordinate_um'],coords)
            selector=(slice(None),idx) if axis=='y' else (idx,slice(None))
            selected=values[selector];supported=mask[selector]
            max_cut=compare(response_cut['values'],selected,supported,phase)
            rows=list(csv.DictReader(io.StringIO(cut_csv(response_cut))))
            other='z' if axis=='y' else 'y'
            np.testing.assert_array_equal([float(row[axis+'_um']) for row in rows],coords)
            assert all(float(row[other+'_um'])==fixed[idx] and row['unit']==expected_units and row['quantity']==quantity for row in rows)
            np.testing.assert_array_equal([r['resolved']=='1' for r in rows],supported)
            csv_error=compare([float(r['value']) if r['resolved']=='1' else None for r in rows],selected,supported,phase)
            assert all(row['value']=='' for row,ok in zip(rows,supported,strict=True) if not ok)
            cuts[axis]=(int(np.count_nonzero(supported)),max(max_cut,csv_error))
        record['quantities'][quantity]={
            'maximum_absolute_error_map_cut_csv':max(max_map,cuts['y'][1],cuts['z'][1]),
            **({'resolved_native':int(mask.sum()),'resolved_on_cuts_yz':[cuts['y'][0],cuts['z'][0]]} if phase else {})}
    for axis,fixed in [('y',z),('z',y)]:
        for edge in [float(fixed[0]),float(fixed[-1])]:
            assert native_cut(folder,config,'epsilon',axis,edge)['sampled_um']==edge
        for bad in [np.nextafter(fixed[0],-np.inf),np.nextafter(fixed[-1],np.inf),float('nan')]:
            try:native_cut(folder,config,'epsilon',axis,bad)
            except CutCoordinateError:pass
            else:raise AssertionError('Invalid fixed coordinate was accepted.')
    checks['endpoint_admission_and_outside_or_nan_refusal']=True
    checks['off_display_native_planes_returned_on_both_axes']=True
    return record


def run(state,baseline,out):
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    subprocess.run([sys.executable,__file__,str(state),'--acquire'],env=env,check=True)
    cases={}
    for name in ('quasi-TE-r96','quasi-TM-r128','quasi-TM-r160'):
        folder=baseline/'runs'/read(baseline/(name+'.json'))['job']
        cases[name]=case(folder)
    cases['rectangular']=case(state/'runs'/read(state/'rectangular.json')['job'])
    rect=cases['rectangular']
    assert rect['native_grid_yz'][0]!=rect['native_grid_yz'][1]
    assert len(set(rect['display_stride_yz']))==2 and min(rect['display_stride_yz'])>1
    for result in cases.values():
        for i,axis in enumerate('yz'):
            assert any(q['resolved_on_cuts_yz'][i]<result['fixed_planes'][axis]['native_samples']
                       for name,q in result['quantities'].items() if name.endswith('_phase'))
    receipt={'schema':'isophotonix-native-full-resolution-strip-cuts-v1','registration_sha256':sha(REGISTRATION),'cases':cases}
    out.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('state',type=Path);p.add_argument('--acquire',action='store_true')
    p.add_argument('--baseline',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    if args.acquire:
        acquire(args.state.resolve())
    else:
        run(args.state.resolve(),args.baseline.resolve(),args.output.resolve())
