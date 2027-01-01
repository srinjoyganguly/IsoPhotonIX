"""Localize mesh-dependent near-field phase over finite tapers using only measured 1550 nm phasors."""
import argparse
import json
from pathlib import Path

import numpy as np

from backend.dataset_catalog import required_report_bytes
from scipy.interpolate import RegularGridInterpolator

from scripts.qualify_fiber_apertures import ROOT, sha

PROTOCOL=ROOT/'docs/verification/finite-fiber-taper-field-protocol.json'
FRACTIONS=np.array([.02,.10,.25,.50,.75,.90,.98])
Z_LO,Z_HI=-.30,.75


def native(path,cache):
    r=json.loads(required_report_bytes(path))
    file=path.parent/r.get('arrays_file','arrays.npz')
    archive=file if file.exists() else cache/(r['arrays_sha256']+'.npz')
    if not r['passed'] or sha(archive)!=r['arrays_sha256']:
        raise ValueError('A verified completed original Maxwell archive is required.')
    directory=r['settings']
    mesh=directory['resolution'];mode=directory.get('grating_material_model','volume-average')
    field=r['field_preview']
    if (field['array'],field['index'],field['wavelength_um'],field['component'])!=('dev_center_fields',[1],1.55,'Ey'):
        raise ValueError('This diagnostic requires the original center Ey phasor.')
    with np.load(archive,allow_pickle=False) as src:
        x=np.asarray(field['horizontal_um'])-.5/mesh
        z=np.asarray(field['vertical_um'])
        values=src['dev_center_fields'][1].astype(np.complex128)
        pml=r['stages']['device']['pml_cells']
        np.testing.assert_array_equal(x,src['dev_grid_x_um'][pml:-pml]-.5/mesh)
        np.testing.assert_array_equal(z,src['dev_grid_z_um'][pml:-pml])
    if directory['geometry']=='lumerical':
        start=-directory['radius']
        end=start+np.sqrt(directory['radius']**2-(directory['width']/2)**2)
    elif directory['geometry']=='tidy3d':
        start,end=-directory['taper'],0.
    else:
        raise ValueError('Unknown published grating taper.')
    return dict(geometry=directory['geometry'],mesh=mesh,model=mode,sha=r['arrays_sha256'],bounds=(start,end),
                z=z,field=RegularGridInterpolator((x,z),values,bounds_error=True))


def score(a,b,x,z):
    points=np.stack(np.broadcast_arrays(x[:,None],z[None,:]),axis=-1)
    left,right=a(points),b(points)
    # Positive trapezoidal weights include each end of the same physical z interval.
    w=np.diff(z)
    weights=.5*(np.r_[0,w]+np.r_[w,0])
    cross=np.sum(np.conj(left)*right*weights,axis=1)
    ll=np.sqrt(np.sum(abs(left)**2*weights,axis=1))
    rr=np.sqrt(np.sum(abs(right)**2*weights,axis=1))
    norm=ll*rr
    coherent=np.divide(abs(cross)**2,norm**2,out=np.zeros_like(norm),where=norm>0)
    strong=(ll>=.01*max(ll)) & (rr>=.01*max(rr)) & (norm>0)
    phase=np.angle(cross)
    relative=np.angle(np.exp(1j*(phase-phase[-1])))
    return coherent,strong,phase,relative


def pair(a,b):
    if a['bounds']!=b['bounds'] or a['geometry']!=b['geometry'] or a['model']!=b['model'] or a['mesh']>=b['mesh']:
        raise ValueError('Expected identical finite taper physics and a strictly finer second mesh.')
    start,end=a['bounds'];x=start+FRACTIONS*(end-start)
    all_scores=[]
    for item in (a,b):
        nodes=item['z'];z=np.r_[Z_LO,nodes[(nodes>Z_LO)&(nodes<Z_HI)],Z_HI]
        all_scores.append(score(a['field'],b['field'],x,z))
    coarse,fine=all_scores
    same_quadrature=abs(np.angle(np.exp(1j*(coarse[3]-fine[3]))))
    eligible=(coarse[0]>=.90)&(fine[0]>=.90)&coarse[1]&fine[1]&(same_quadrature<=.02)
    eligible&=eligible[-1]
    return dict(geometry=a['geometry'],material=a['model'],meshes=[a['mesh'],b['mesh']],archives=[a['sha'],b['sha']],
                taper_x_um=[start,end],sampled_x_um=x.tolist(),z_interval_um=[Z_LO,Z_HI],
                coarse_quadrature_squared_shape_overlap=coarse[0].tolist(),fine_quadrature_squared_shape_overlap=fine[0].tolist(),
                strong_both_meshes=(coarse[1]&fine[1]).tolist(),raw_complex_overlap_phase_rad=fine[2].tolist(),
                quadrature_change_rad=same_quadrature.tolist(),qualified=eligible.tolist(),
                relative_to_wide_end_rad=[float(v) if ok else None for v,ok in zip(fine[3],eligible)],
                resolved_over_point_one_rad=[bool(abs(v)>.10) if ok else None for v,ok in zip(fine[3],eligible)])


def check_limits():
    x=np.linspace(0.,1.,7);z=np.linspace(-.3,.75,20)
    def wave(k):
        return lambda p:np.exp(-1j*k*p[...,0])*np.exp(-p[...,1]**2)
    coherence,strong,_,phase=score(wave(4.),wave(4.3),x,z)
    np.testing.assert_allclose(coherence,1,rtol=0,atol=1e-12)
    np.testing.assert_allclose(phase,-.3*(x-x[-1]),rtol=0,atol=1e-12)
    assert strong.all()
    zero=lambda p:np.zeros_like(p[...,0],dtype=complex)
    assert not score(zero,wave(1),x,z)[1].any()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pair',type=Path,nargs=2,action='append',required=True)
    cli.add_argument('--cache',type=Path,default=ROOT/'datasets/calibration-arrays')
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args(); check_limits()
    result=dict(protocol_sha256=sha(PROTOCOL),scope='Relative complex centerline Ey shape on two measured meshes. Port power, unwrapped delay and external phase are outside this observable.',
                fractions=FRACTIONS.tolist(),cases=[pair(native(l,args.cache),native(r,args.cache)) for l,r in args.pair])
    with args.output.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write('\n')
