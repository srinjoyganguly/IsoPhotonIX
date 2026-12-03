"""Measure native MPB slab bands and compare against open analytic and independent conservative FD eigenvalues."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.slab_mode_results import acquire,read_modes


def finite_difference(wave,n,nc,d,span,pol,count):
    cells=round(span*256);dy=span/cells
    y=(np.arange(cells)+.5)*dy-span/2
    eps=np.where(abs(y)<d/2,n*n,nc*nc)
    k0=2*np.pi/wave;mass=1/eps if pol=='TM' else np.ones(cells)
    f=2*mass[:-1]*mass[1:]/(mass[:-1]+mass[1:])
    diag=(k0**2*(np.ones(cells) if pol=='TM' else eps)-(np.r_[2*mass[0],f]+np.r_[f,2*mass[-1]])/dy**2)/mass
    off=f/(dy**2*np.sqrt(mass[:-1]*mass[1:]))
    beta2=eigh_tridiagonal(diag,off,eigvals_only=True,select='i',select_range=(cells-count,cells-1))
    return np.sqrt(beta2[::-1])/k0


def one(cfg,path):
    cfg=json.loads(json.dumps(cfg));path.mkdir(parents=True,exist_ok=True)
    meta=acquire(cfg,path);meta['config']=cfg
    (path/'metadata.json').write_text(json.dumps(meta,indent=2))
    a=read_modes(path,cfg,meta);sel=a['computed'];n=meta['geometry_summary'];fd=[]
    for wave in a['wavelength_um']:
        fd.append(finite_difference(wave,n['core_index'],n['cladding_index'],n['thickness_um'],16.,cfg['polarization'],cfg['mode_count']))
    fd=np.asarray(fd)
    gram=abs(a['profile_gram'])**2;off=np.broadcast_to(~np.eye(cfg['mode_count'],dtype=bool),gram.shape)&np.isfinite(gram)
    row=dict(resolution=cfg['resolution'],span_um=n['span_um'],polarization=cfg['polarization'],native_seconds=meta['total_seconds'],versions=meta['versions'],
         computed_pairs=int(sel.sum()),qualified_pairs=int(a['qualified'].sum()),status=meta['reasons'],neff=[[float(v) if np.isfinite(v) else None for v in line] for line in a['neff']],
         max_abs_neff=float(np.max(abs(a['neff'][sel]-a['analytic_neff'][sel]))),max_abs_group_index=float(np.max(abs(a['group_index'][sel]-a['analytic_group_index'][sel]))),
         min_squared_overlap=float(np.min(a['profile_overlap'][sel])),max_offdiagonal_squared_overlap=float(np.max(gram[off],initial=0)),
         max_power_error=float(np.max(abs(a['power'][sel]-1))),independent_fd_max_abs_neff=float(np.max(abs(a['neff'][sel]-fd[sel]))),
         archive_sha256=hashlib.sha256((path/'arrays.npz').read_bytes()).hexdigest())
    return row,a['neff']


def run(template,store):
    protocol=ROOT/'docs/verification/slab-modes-protocol.json'
    rows=[];differences={};vendor=[]
    for pol in ('TE','TM'):
        cfg={**template,'polarization':pol};data={}
        for resolution,span in ((32,12),(64,12),(96,12),(64,16)):
            cfg=json.loads(json.dumps(cfg));cfg['resolution']=resolution;cfg['geometry']['domain']['y']=float(span)
            tag=pol+'-'+str(resolution)+'-'+str(span)
            r,data[resolution,span]=one(cfg,store/tag);rows.append(r)
        diff=lambda a,b:float(np.nanmax(abs(data[a]-data[b])))
        differences[pol]=dict(mesh_64_to_96=diff((64,12),(96,12)),domain_12_to_16=diff((64,12),(64,16)))
    for key,n,nc,d,reference in [('COMSOL slab TE0',1.5,1.,1.,None),('Ansys MODE stated index',3.48,1.44,.22,2.84825),
                                 ('Ansys MODE script index',3.47668,1.44,.22,2.84825)]:
        cfg={**json.loads(json.dumps(template)),'wavelength_um':[1.55],'resolution':96,'mode_count':1,'cladding_index':nc}
        cfg['geometry']['objects'][0]['size']['y']=d;cfg['geometry']['objects'][0]['refractive_index']=n
        r,_=one(cfg,store/key.replace(' ','-'));entry=dict(case=key,core_index=n,cladding_index=nc,thickness_um=d,**r)
        entry.update(vendor_neff=reference,computed_minus_vendor=None if reference is None else r['neff'][0][0]-reference)
        vendor.append(entry)
    return dict(schema='isophotonix-slab-modes-qualification-v1',protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),rows=rows,mesh_and_domain=differences,
        references=vendor,control_scope='FD grid 256 cells/um with midpoint material; primary interfaces exactly align with cell faces. Ansys 220 nm is not grid-aligned on the FD control. COMSOL quantity is its documented analytic reference.',
        prior_rejected='Meep 1.35 and MPB 1.12 binding find_k callbacks renumber a single-band request from 1; first pilot returned valid higher beta but the fundamental fields and velocities. Rejected. Acquisition now explicitly solves at the returned k and reads the requested physical band, checks frequency, parity overlap and orthogonality. The two initial spectra stay in the local campaign directory.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('directory',type=Path);p.add_argument('receipt',type=Path)
    a=p.parse_args();r=run(json.loads(a.config.read_bytes()),a.directory);a.receipt.write_text(json.dumps(r,indent=2,allow_nan=False)+chr(10))
    print(json.dumps({'differences':r['mesh_and_domain'],'finest':[(v['polarization'],v['max_abs_neff'],v['max_abs_group_index'],v['independent_fd_max_abs_neff']) for v in r['rows'] if v['resolution']==96]}))
