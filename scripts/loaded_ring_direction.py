"""Read both counter-propagating states at the unshifted ring's east and west tangents."""
import argparse
import importlib.metadata
import sys
import json
from pathlib import Path
import time

import numpy as np

from scripts import loaded_ring_x_registration as loaded
from scripts.isolated_ring_bend_material import half_ring_inverse,half_ring_planar
from scripts.reciprocal_ring_wall import reciprocal_links
from scripts.ring_wall_tensor import wall_inverse

PROTOCOL='docs/verification/loaded-ring-direction-protocol.json'
SOURCES=('scripts/loaded_ring_direction.py','scripts/isolated_ring_bend_material.py',
         'scripts/curved_ring_coupler.py','scripts/loaded_ring_x_registration.py',PROTOCOL)
WAVELENGTHS=np.array([1.5435,1.544775,1.545,1.545675,1.5465,1.5475,1.5483870967741937,1.55,1.5500920771652973])
FRACTIONS=np.array([.8,.9,1.])
SIDES=('east','west')
ORDER=('straight-plus','straight-minus','east-plus','east-minus','west-plus','west-minus','ring')
PLANES=(-.25,0.,.25)
ROOT=Path(__file__).resolve().parents[1]


def configuration(case):
    if case not in ORDER:raise ValueError('Unregistered circulation reference.')
    g=dict(loaded.configuration(20,'zero')['geometry'],case=case)
    g['origin_um']=(-np.asarray(g['shape'])/(2*g['resolution'])).tolist()
    r=g['resolution'];ap=2*g['half_ap'];R=g['radius_um'];shape=np.array(g['shape'])
    def plane(name,axis,world,sign):
        size=np.array([ap,ap,ap]);size[axis]=1
        start=np.rint(np.array(world)*r+shape/2).astype(int)-size//2
        return dict(name=name,axis=axis,inward_sign=sign,start=start.tolist(),size=size.tolist())
    def tangent(side,t):
        return plane(f'{side}-y{t:+.2f}',1,[(R if side=='east' else -R),t,0.],1)
    if case=='ring':
        role='coupler';names=['in_left','through','drop','add_side']
        ports=[dict(name=n,axis=0,inward_sign=1,start=list(start),size=[1,ap,ap]) for n,start in zip(names,g['ports'],strict=True)]
        source_start=[g['source_x'],*g['ports'][0][1:]]
        sides=SIDES;duration=3200.
    elif case.startswith('straight'):
        # The west straight has the same (integer-translated) Yee cross section.
        sign=1 if case.endswith('plus') else -1
        ports=[plane('in_left',1,[R,-sign*2.,0.],sign),plane('out',1,[R,sign*2.,0.],-sign)]
        source_start=ports[0]['start'].copy();source_start[1]-=sign*round(.8*r)
        sides=('east',);duration=160.;role='leg-reference'
    else:
        side,direction=case.split('-');sign=1 if direction=='plus' else -1
        # A bottom injection travels to +y around either semicircle. Both
        # guide ends point toward x<0 on the east, x>0 on the west.
        sx=1 if side=='east' else -1
        ports=[plane('in_left',0,[-sx*3.85,-sign*R,0.],sx),
               plane('out',0,[-sx*3.85,sign*R,0.],sx)]
        source_start=ports[0]['start'].copy();source_start[0]-=sx*round(.8*r)
        sides=(side,);duration=240.;role='bend'
    return dict(study='r20-internal-ring-directions',geometry=g,launch='in',role=role,ports=ports,
           source_grid_start=source_start,observer_ports=[tangent(s,t) for s in sides for t in PLANES],
           observer_sides=list(sides),basis_um=[1.49,1.52,1.55,1.58,1.61],wavelength_um=WAVELENGTHS.tolist(),
           duration_um_c=duration,pulse_end_um_c=12/.14,whole_field_diagnostic=True,
           protocol_sha256=loaded.digest(PROTOCOL))


def material(g,role):
    if g['case']=='ring':
        from scripts import calibrate_loaded_ring3d as ring
        return wall_inverse(g,False,ring.disk_fractions,ring.lateral_fraction,ring.permittivity)
    if g['case'].startswith('straight'):
        return half_ring_inverse(g,'leg-reference')
    sign=-1 if g['case'].startswith('east') else 1
    def rotated(x,y,dx,r,w,gap,_role):
        frac,nu,nv=half_ring_planar(y,sign*x,dx,r,w,gap,'bend')
        return frac.T,sign*nv.T,nu.T
    return half_ring_inverse(g,role,rotated)


class SurfaceDFT:
    """Receive one short native block at a time; keep all registered complex surfaces."""
    def __init__(self,ports,wavelengths=WAVELENGTHS,origin=(0.,0.,0.),dx=1.):
        self.ports=ports;self.waves=np.array(wavelengths,float);self.origin=np.asarray(origin);self.dx=float(dx)

    def start(self,sample_dt,n):
        self.dt=float(sample_dt);self.count=int(n);self.cuts=(FRACTIONS*n).astype(int)
        self.seen=0;self.sums=None;self.saved=[]

    def sample(self,new,old,interpolate,jnp):
        measured=[]
        for p in self.ports:
            bounds=tuple(slice(i-1,i+n+1) for i,n in zip(p['start'],p['size']))
            sl=(slice(None),*bounds)
            e,h=interpolate(new.E[sl],(old.H[sl]+new.H[sl])/2)
            measured.append(jnp.stack([e[0,:,0],e[2,:,0],h[0,:,0],h[2,:,0]]))
        return jnp.stack(measured)

    def accumulate(self,field):
        if not np.isfinite(field).all():raise ValueError('Nonfinite native interior observation.')
        if self.sums is None:self.sums=np.zeros((len(self.waves),*field.shape[1:]),np.complex128)
        start=self.seen;stop=start+len(field)
        for end in [int(c) for c in self.cuts if start<c<=stop]+([stop] if stop not in self.cuts else []):
            t=(np.arange(self.seen+1,end+1)*self.dt)
            w=self.dt*np.exp(2j*np.pi*t[None,:]/self.waves[:,None])
            v=field[self.seen-start:end-start].reshape(len(t),-1)
            self.sums+=(w@v).reshape(self.sums.shape)
            self.seen=end
            if end in self.cuts:self.saved.append(self.sums.copy())

    def arrays(self):
        if self.seen!=self.count or len(self.saved)!=len(self.cuts):raise ValueError('Incomplete native Fourier windows.')
        return dict(surface_EH_y=np.asarray(self.saved),surface_wavelength_um=self.waves,
                    surface_window_fraction=FRACTIONS,surface_time_cut_indices=self.cuts,
                    surface_component=np.array(['Ex','Ez','Hx','Hz']),surface_sample_dt_um_c=np.asarray(self.dt),
                    surface_grid_indices=np.array([p['start'] for p in self.ports]),surface_grid_sizes=np.array([p['size'] for p in self.ports]),
                    surface_x_um=np.array([self.origin[0]+self.dx*(p['start'][0]+np.arange(p['size'][0])) for p in self.ports]),
                    surface_y_um=np.array([self.origin[1]+self.dx*p['start'][1] for p in self.ports]),
                    surface_z_um=np.array([self.origin[2]+self.dx*(p['start'][2]+.5+np.arange(p['size'][2])) for p in self.ports]))


def shared_geometry(output):
    cfg=configuration('ring');g=cfg['geometry']
    device=material(g,'coupler')
    archived=loaded.archive(20)[0]['stages']['device']['material_sha256']
    from scripts.calibrate_loaded_ring3d import fingerprint
    if fingerprint(device)!=archived:raise ValueError('Full-device material differs from archived tensor.')
    common=(1/g['silicon_index']**2,1/g['top_index']**2)
    dl=reciprocal_links(device,*common)[0]
    controls={}
    for side in SIDES:
        cfg=configuration(side+'-plus');a=material(cfg['geometry'],'bend');al=reciprocal_links(a,*common)[0]
        fields=[]
        for p in cfg['observer_ports']:
            ix=(slice(None),*(slice(j-1,j+n+1) for j,n in zip(p['start'],p['size'])))
            entry={}
            for name,x,y in [('inverse_epsilon',a,device),('reciprocal_links',al,dl)]:
                aa=x[ix];bb=y[ix];entry[name]=dict(max_abs=float(np.max(abs(aa-bb))),count=int(aa.size),
                                                   both_sha256=[fingerprint(aa),fingerprint(bb)])
            fields.append(entry)
        controls[side]=fields;del a,al
    straight=material(configuration('straight-plus')['geometry'],'leg-reference')
    for i in range(3):
        pp=configuration('ring')['observer_ports']
        e,w=[(slice(None),*(slice(j-1,j+n+1) for j,n in zip(p['start'],p['size']))) for p in (pp[i],pp[3+i])]
        if not np.array_equal(straight[e],straight[w]):raise ValueError('The straight ring tangents do not share their registered slice.')
    m=max(v['max_abs'] for rows in controls.values() for row in rows for v in row.values())
    out=dict(protocol_sha256=loaded.digest(PROTOCOL),native_full_tensor_sha256=archived,curved=controls,
             straight_opposite_side_match=True,max_abs=m,qualified=m<=3e-7)
    output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    if not out['qualified']:raise ValueError('Curved controls differ from the loaded ring beyond the declared threshold.')
    return out


def acquire(case,directory,geometry):
    from scripts.curved_ring_coupler import acquire_config
    from scripts.profile_ring_wall_memory import memory
    cfg=configuration(case);dirpath=Path(directory);dirpath.mkdir(parents=True,exist_ok=True)
    prior=json.loads(geometry.read_bytes())
    if not prior['qualified'] or prior['protocol_sha256']!=loaded.digest(PROTOCOL):
        raise ValueError('Match native geometry before using CUDA.')
    before=dict(zip(('used','free','total'),memory()))
    if before['free']<6204:raise MemoryError('Less than archived r20 reserve plus 512 MiB observation allowance.')
    started=time.monotonic()
    def source_wave(native,_):
        from scripts.calibrate_loaded_ring3d import fingerprint
        return {k:fingerprint(np.asarray(getattr(native,'_'+k))) for k in ('E','H','time_offset_E','time_offset_H')}
    observer=SurfaceDFT(cfg['observer_ports'],origin=cfg['geometry']['origin_um'],dx=1/cfg['geometry']['resolution'])
    try:
        m=acquire_config(cfg,case,dirpath,material,extra_sources=SOURCES,
                         field_observer=observer,waveform_probe=source_wave)
    except Exception as exc:
        error=dirpath/(case+'-'+str(time.time_ns())+'.error.json')
        error.write_text(json.dumps(dict(case=case,message=str(exc),pre_run_MiB=before,wall_s=time.monotonic()-started)))
        raise
    if m['performance']['cuda_event_elapsed_seconds'] is None:raise ValueError('The native GPU clock was unavailable.')
    receipt=dirpath/(case+'-resource.json')
    if not receipt.exists():
        receipt.write_text(json.dumps(dict(case=case,stage_sha256=loaded.digest(dirpath/(case+'.json')),
                  geometry_certificate_sha256=loaded.digest(geometry),pre_run_MiB=before,post_run_MiB=dict(zip(before,memory())),
                  python=sys.version.split()[0],versions={k:importlib.metadata.version(k) for k in ('numpy','scipy','fdtdx','jax','jaxlib','tidy3d','jax-cuda12-plugin')},
                  worker_wall_s=time.monotonic()-started),indent=2)+'\n')
    print(case,m['performance']['cuda_event_elapsed_seconds'],m['performance']['steps'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('geometry','acquire'))
    parser.add_argument('--geometry',required=True,type=Path);parser.add_argument('--case',choices=ORDER);parser.add_argument('--directory',type=Path)
    args=parser.parse_args()
    if args.action=='geometry':print(shared_geometry(args.geometry)['max_abs'])
    else:acquire(args.case,args.directory,args.geometry)
