"""Run native propagation through a disk, a ring and a rotated polygon containing a real hole."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.beamz_planar import example_planar, BeamzPlanarStudy
from backend.beamz_planar_results import read_arrays


def configuration():
    cfg=example_planar().model_dump()
    for kind,x,radius in [('cylinder',-.55,.18),('ring',0.,.22),('polygon',.55,.22)]:
        obj=deepcopy(cfg['geometry']['objects'][0])
        obj.update(kind=kind,id=kind,name='Native '+kind,radius=radius,inner_radius=.1,
                   position={'x':x,'y':.8,'z':0.},size={'x':2*radius,'y':.4,'z':1.})
        if kind=='polygon':
            points=lambda xy:[dict(x=x,y=y) for x,y in xy]
            obj.update(rotation_deg=25.,vertices=points([(-.22,-.20),(.22,-.20),(.22,.20),(-.22,.20)]),
                       holes=[points([(-.09,-.08),(-.09,.08),(.09,.08),(.09,-.08)])])
        cfg['geometry']['objects'].append(obj)
    return BeamzPlanarStudy.model_validate(cfg).model_dump()


def check(folder,native,baseline):
    cfg=configuration();folder.mkdir(exist_ok=True,parents=True)
    cfg_path=folder/'config.json';meta_path=folder/'metadata.json'
    if meta_path.exists():
        if json.loads(cfg_path.read_bytes())!=cfg:raise ValueError('Saved native geometry differs from this prescription.')
    else:
        cfg_path.write_text(json.dumps(cfg,indent=2))
        with (folder/'worker.log').open('w') as log:
            subprocess.run([native,'-m','backend.worker',str(cfg_path),str(folder)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,
                           env={**os.environ,'JAX_PLATFORMS':'cpu','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
    m=json.loads(meta_path.read_bytes());a=read_arrays(folder,cfg,m)
    def centers(v):return (v[:-1]+v[1:])/2
    x,y=np.meshgrid(centers(a['device_x_um']),centers(a['device_y_um']))
    dy=y-.8
    dr=np.hypot(x,dy);dc=np.hypot(x+.55,dy)
    theta=np.deg2rad(25);lx=np.cos(theta)*(x-.55)+np.sin(theta)*dy;ly=-np.sin(theta)*(x-.55)+np.cos(theta)*dy
    def rect(a,b):
        px=np.abs(lx)-a;py=np.abs(ly)-b
        return np.hypot(np.maximum(px,0),np.maximum(py,0))+np.minimum(np.maximum(px,py),0)
    outer=rect(.22,.20);hole=rect(.09,.08)
    signs=np.stack([dc-.18,np.maximum(dr-.22,.1-dr),np.maximum(outer,-hole)])
    dist=np.min(signs,axis=0);region=(y>.53)&(y<1.11)&(np.abs(x)<.87);guard=np.abs(dist)>.066
    expected=np.where(dist<0,4.,1.44**2)
    use=region&guard
    errors=np.abs(a['device_epsilon']-expected)
    max_err=float(np.max(errors[use]));counts={k:int((use&mask).sum()) for k,mask in [('material',dist<0),('cladding',dist>0)]}
    if max_err>1e-5 or min(counts.values())==0:raise ValueError(f'Native shape classification failed at {int(np.sum(use&(errors>1e-5)))} cells out of {counts}.')
    probes={}
    # Check deepest as-built cells in the true-cladding interiors, including narrow holes smaller than the conservative wide-area guard.
    for label,offset,eps in [('disk_center',-.55,4.),('ring_center',0.,1.44**2),('polygon_hole_center',.55,1.44**2),('ring_wall',.16,4.)]:
        r,c=np.unravel_index(np.argmin((x-offset)**2+dy**2),x.shape)
        probes[label]={'xy_um':[float(x[r,c]),float(y[r,c])],'epsilon':float(a['device_epsilon'][r,c])}
        if abs(probes[label]['epsilon']-eps)>1e-5:raise ValueError(f'Native {label} material disagrees with prescription.')
    with np.load(baseline) as plain:
        relative=float(np.linalg.norm(a['device_frames']-plain['device_frames'])/np.linalg.norm(plain['device_frames']))
    if relative<=1e-4:raise ValueError('Added material did not influence propagating fields.')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(schema='isophotonix-beamz-native-shape-check-v1',procedure='scripts/check_beamz_planar_shapes.py',
                solver=m['versions'],device=m['actual_device'],shape=[*a['device_epsilon'].shape],checked_cells=counts,
                max_permittivity_discrepancy_away_from_boundaries=max_err,probes=probes,relative_l2_changed_Ez_snapshots=relative,
                valid_bin=a['valid_bin'].tolist(),maximum_residual=a['maximum_residual'].tolist(),timings=m['timings'],
                config_sha256=sha(cfg_path),native_array_sha256=sha(folder/'arrays.npz'),baseline_sha256=sha(baseline))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--native',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True)
    o=p.parse_args();result=check(o.output.absolute(),o.native,o.baseline)
    o.receipt.write_text(json.dumps(result,indent=2,allow_nan=False)+chr(10));print(result['probes'])
