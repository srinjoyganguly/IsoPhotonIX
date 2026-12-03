"""Retain a signed interior electric-field slice from an existing immutable native restart state."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.measure_finite_metric import indices,sha


def axes(binding):
    from scripts.calibrate_finite_grating import settings
    from scripts.finite_grating_metric_grid import mesh
    from scripts.metric_observation_plane import center_observation
    geometry=binding['geometry'];nm=binding['local_tooth_nm']
    if geometry=='tidy3d':
        model=settings(geometry,12)
        x,y,z0=mesh(nm,geometry);z,_=center_observation(z0)
    elif geometry=='lumerical':
        from scripts.metric_focusing_setup import axes as focusing_axes,parameters
        model=parameters(geometry);(x,y,z),_=focusing_axes(geometry,nm)
    else:raise ValueError('Unknown full grating extent.')
    if [len(x)-1,(len(y)-1)//2,len(z)-1]!=binding['half_y_shape']:
        raise ValueError('The registered rectilinear state shape differs.')
    return model,(x,y,z)


def sparse_indices(axis,step):
    # Select real existing nodes. Never interpolate signed oscillatory amplitudes.
    selected=[0]
    for i in range(1,len(axis)-1):
        if axis[i+1]-axis[selected[-1]]>step:
            selected.append(i)
    return np.asarray([*selected,len(axis)-1])


def capture(directory,output):
    from scripts.metric_native_checkpoint import known_file
    source=json.loads((directory/'resume.json').read_bytes());b=source['binding'];end=source['end']
    if b['fdtdx_version']!='0.6.3' or b['domain']!='mirror-y' or b['device'] not in ('cuda:0','gpu:0'):
        raise ValueError('An explicitly registered native NVIDIA half-domain field is required.')
    scientific=Path(__file__).resolve().parent
    for name,key in [('finite_grating_metric_grid','grid_implementation_sha256'),('metric_observation_plane','observation_implementation_sha256')]:
        if sha(scientific/(name+'.py'))!=b[key]:raise ValueError('The native physical grid definition has changed.')
    if b['geometry']=='lumerical':
        for module,key in (('metric_focusing_grating','curved_geometry_sha256'),('metric_focusing_setup','fiber_implementation_sha256')):
            if sha(scientific/(module+'.py'))!=b[key]:
                raise ValueError('The focusing material or fiber differs from the registered state.')
    model,(x,y,z)=axes(b)
    near=(len(y)-1)//2
    y_at=(y[near]+y[near+1])/2
    xlo,xhi=indices(x,x[0]+model['pml'],x[-1]-model['pml'])
    zlo,zhi=indices(z,z[0]+model['pml'],z[-1]-model['pml'])
    original=known_file(directory,source['state_file'])
    with original.open('rb') as fp:
        if hashlib.file_digest(fp,'sha256').hexdigest()!=source['state_sha256']:
            raise ValueError('Original transient state digest differs.')
        fp.seek(0)
        with np.load(fp,allow_pickle=False) as raw:
            electric=raw['leaf_0']
            if electric.shape!=(3,*b['half_y_shape']) or electric.dtype!=np.float32:
                raise ValueError('Unexpected native signed electric field vector.')
            fields=electric[1,xlo:xhi,0,zlo:zhi].copy()
    if not np.isfinite(fields).all():raise ValueError('Invalid instantaneous electric field.')
    output.mkdir(parents=True,exist_ok=True)
    stem=f"{b['geometry']}-{b['local_tooth_nm']}nm-{b['role']}-{end}"
    raw=output/(stem+'.npz');receipt=output/(stem+'.json')
    if raw.exists() or receipt.exists():raise FileExistsError(stem)
    with raw.open('xb') as fp:
        np.savez_compressed(fp,Ey=fields,x_um=x[xlo:xhi],z_um=z[zlo:zhi],y_um=y_at)
    row=dict(schema=1,layout=b['geometry'],role=b['role'],mesh_nm=b['local_tooth_nm'],device=b['device_kind'],
             guide_receiver_x_um=float(model['output_x'] if b['geometry']=='lumerical' else -model['taper']-model['buffer']/2),component='Ey',component_unit='native instantaneous electric field, arbitrary units',grid_index='Native E[1,x,0,z] on the positive side of the electric mirror. Ey lies on integer x/z nodes and at the positive y half-cell.',
             dt_seconds=b['dt_seconds'],completed_steps=end,completed_duration_fs=end*b['dt_seconds']*1e15,
             detector_sample_fs=(end-1)*b['dt_seconds']*1e15,full_xz_shape=list(fields.shape),native_y_um=y_at,
             native_state_sha256=source['state_sha256'],native_step_worker_sha256=b['worker_sha256'],
             slice_sha256=sha(raw),max_abs=float(np.max(abs(fields))),min_signed=float(np.min(fields)),max_signed=float(np.max(fields)),
             definition='Real field after native E/H updates. The native phasor detector samples the updated E at time index completed_steps-1. Every saved spatial sample is an unmodified float32 from the original signed restart state.')
    receipt.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    return row


def display(receipt):
    row=json.loads(receipt.read_bytes());raw=receipt.with_suffix('.npz')
    if sha(raw)!=row['slice_sha256']:raise ValueError('The full-resolution transient slice changed.')
    with np.load(raw,allow_pickle=False) as ar:
        x=ar['x_um'];z=ar['z_um'];v=ar['Ey']
        use_z=np.flatnonzero((z>=-.65-1e-10)&(z<=1.18+1e-10))
        xi=sparse_indices(x,.215);zi=use_z[sparse_indices(z[use_z],.100)]
        a=np.ascontiguousarray(v[np.ix_(xi,zi)],dtype='<f4')
    def boundaries(axis):
        mid=(axis[:-1]+axis[1:])/2
        return np.r_[axis[0],mid,axis[-1]].tolist()
    return dict(kind='transient',field='Ey',sample_x_um=x[xi].tolist(),sample_z_um=z[zi].tolist(),
                pixel_x_edges_um=boundaries(x[xi]),pixel_z_edges_um=boundaries(z[zi]),
                plane_y_um=row['native_y_um'],detector_sample_fs=row['detector_sample_fs'],completed_steps=row['completed_steps'],
                amplitude_unit=row['component_unit'],source_sha256=row['native_state_sha256'],full_slice_sha256=row['slice_sha256'],
                role=row['role'],guide_receiver_x_um=row['guide_receiver_x_um'],full_xz_shape=row['full_xz_shape'],wavelength_um=[],shape=[1,1,*a.shape],
                encoding='little-endian float32; selected original x and z indices, no interpolation',payload=base64.b64encode(a.tobytes()).decode())


def follow(directory,output,geometry,mesh):
    # Full source/device stores are replaced each step window. The open descriptor in capture
    # remains tied to the physical inode even if the next native checkpoint retires that name.
    stem=f'{geometry}-mirror-y-{mesh}nm-device-run-gpu'
    state=directory/(stem+'-resume');until=time.monotonic()+2*3600
    while time.monotonic()<until:
        if (directory/(stem+'.json')).is_file():return
        try:
            m=json.loads((state/'resume.json').read_bytes())
            fs=m['end']*m['binding']['dt_seconds']*1e15
            # The two preselected mid-pulse transport snapshots are widely separated in time.
            if any(abs(fs-v)<1 for v in (360,600)) and not (output/f"{geometry}-{mesh}nm-device-{m['end']}.json").exists():
                r=capture(state,output);print(r['layout'],r['completed_steps'],r['max_abs'],flush=True)
            if fs>601:return
        except FileNotFoundError:
            pass
        time.sleep(2)
    raise TimeoutError('No full native device checkpoint was observed within two hours.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    one=sub.add_parser('capture');one.add_argument('--checkpoint',required=True,type=Path);one.add_argument('--output',required=True,type=Path)
    d=sub.add_parser('display');d.add_argument('--receipt',required=True,type=Path);d.add_argument('--output',required=True,type=Path)
    q=sub.add_parser('watch');q.add_argument('--native',required=True,type=Path);q.add_argument('--output',required=True,type=Path)
    q.add_argument('--geometry',required=True,choices=('tidy3d','lumerical'));q.add_argument('--mesh-nm',required=True,type=int,choices=(40,20))
    a=p.parse_args()
    if a.action=='capture':print(json.dumps(capture(a.checkpoint,a.output)),flush=True)
    elif a.action=='watch':follow(a.native,a.output,a.geometry,a.mesh_nm)
    else:
        with a.output.open('x') as fp:json.dump(display(a.receipt),fp,separators=(',',':'),allow_nan=False);fp.write('\n')
