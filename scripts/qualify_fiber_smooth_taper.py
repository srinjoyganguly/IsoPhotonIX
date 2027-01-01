"""Independent outgoing multilayer pole and width-dependent propagation integral for the filed Ansys taper."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from backend.dataset_catalog import required_report_bytes
from scipy.optimize import brentq, root

from scripts.calibrate_finite_grating import grid
from scripts.grating_phase_matching import continuous_te
from scripts.lumerical_grating3d import model
from scripts.qualify_fiber_apertures import ROOT, sha

WAVE=1.55
K=2*np.pi/WAVE
PROTOCOL=ROOT/'docs/verification/finite-fiber-smooth-taper-protocol.json'
FRACTIONS=np.array([.02,.10,.25,.50,.75,.90,.98])


def filled(z,h,lo,hi):
    return np.clip((np.minimum(z+.5*h,hi)-np.maximum(z-.5*h,lo))/h,0.,1.)


def temporal_k(h, wavelength=WAVE):
    cdt=.99*h/np.sqrt(3.)
    return 2*np.sin(.5*(2*np.pi/wavelength)*cdt)/cdt


def outward_factor(beta,medium,h,kt):
    # exp(+i kz h) at the top, or over a negative step for the bottom outgoing wave.
    # Continue the propagating branch in bulk Si and the decaying branch in the cover.
    kz_h=np.arccos(complex(1+.5*h*h*(beta**2-kt**2*medium)))
    if (beta.real**2>kt**2*medium and kz_h.imag<0) or (beta.real**2<=kt**2*medium and kz_h.real<0):
        kz_h=-kz_h
    return np.exp(1j*kz_h)


@lru_cache(maxsize=512)
def slab_index(mesh,epsilon_bytes,lower,upper,seed,wavelength=WAVE):
    h=1/mesh; kt=temporal_k(h,wavelength)
    eps=np.frombuffer(epsilon_bytes,dtype='<f8')
    def equation(values):
        neff=complex(*values);beta=kt*neff
        previous=outward_factor(beta,lower,h,kt);current=1.+0j
        for c in 2+h*h*(beta**2-kt**2*eps):
            previous,current=current,c*current-previous
        # The last point is a ghost node in the outgoing top-cover solution.
        residual=current-outward_factor(beta,upper,h,kt)*previous
        return [residual.real,residual.imag]
    answer=root(equation,[seed,1e-6],tol=1e-10)
    value=complex(*answer.x)
    if not answer.success or np.linalg.norm(equation(answer.x))>1e-4 or not 1.45<value.real<3.5:
        raise ValueError(f'Outgoing TE0 pole failed at {mesh} cells/µm: {answer.message}, {value}.')
    return value


def make_vertical_stack(m,mesh,x,symmetric=False):
    h=1/mesh
    # Match the Ey half-step in z, plus the scalar-position background averaging
    # that the full FDTDX grating preserves outside the partial silicon interface.
    values=grid(dict(m,resolution=mesh))[2][2]
    z=values[(values>=-1.22)&(values<=1.32)]-.5*h
    oxide=m['n_oxide']**2;silicon=m['n_si']**2
    if symmetric:
        base=np.full_like(z,oxide);lower=upper=oxide
    else:
        def background(pos):
            radius=abs((x-m['fiber_center_x']-pos*np.tan(np.deg2rad(m['angle_deg'])))*np.cos(np.deg2rad(m['angle_deg'])))
            cover=np.where(radius<m['fiber_radius'],m['fiber_core_n']**2,np.where(radius<m['fiber_cladding_radius'],m['fiber_clad_n']**2,1.))
            return oxide+filled(pos,h,m['oxide_top'],np.inf)*(cover-oxide)+filled(pos,h,-np.inf,-m['oxide_bottom'])*(silicon-oxide)
        base=.5*(background(z-.5*h)+background(z+.5*h))
        lower,upper=float(base[0]),float(base[-1])
    eps=base+filled(z,h,0.,m['height'])*(silicon-oxide)
    return np.ascontiguousarray(eps,dtype='<f8'),lower,upper


def local_index(m,mesh,x,width,symmetric=False,wavelength=WAVE):
    edge=m['n_oxide']
    eps,lower,upper=make_vertical_stack(m,mesh,x,symmetric)
    nv=slab_index(mesh,eps.tobytes(),lower,upper,continuous_te(m,m['height'],wavelength),wavelength)
    return lateral_index(nv.real,edge,width,mesh,wavelength),nv


def lateral_index(core, edge, width, mesh, wavelength=WAVE):
    """TM lateral slab for dominant Ey normal to the sidewalls, on the Yee propagation lattice."""
    h=1/mesh
    kt=temporal_k(h,wavelength)
    v=kt*width/2*np.sqrt(core**2-edge**2)
    u=brentq(lambda t:t*np.tan(t)-(core/edge)**2*np.sqrt(max(v*v-t*t,0.)),0,min(v,np.pi/2)-1e-12)
    transverse_beta=np.sqrt((kt*core)**2-(2*u/width)**2)
    beta=2*np.arcsin(h*transverse_beta/2)/h
    return float(beta/(2*np.pi/wavelength))


def study(mesh,count,*,constant_width=False,wavelength=WAVE):
    m=model(mesh)
    start=-m['radius'];length=np.sqrt(m['radius']**2-(m['width']/2)**2)
    a,b=FRACTIONS[0],FRACTIONS[-1]
    s=np.unique(np.round(np.r_[np.linspace(a,b,count),FRACTIONS],14))
    xs=start+length*s
    widths=m['width']+(m['guide_width']-m['width'])*(1-s)**m['taper_exponent']
    if constant_width:widths[:]=m['guide_width']
    solves=[local_index(m,mesh,x,w,wavelength=wavelength) for x,w in zip(xs,widths)]
    n=np.array([item[0] for item in solves]);iv=np.array([item[1] for item in solves])
    increments=.5*(n[1:]+n[:-1])*(2*np.pi/wavelength)*np.diff(xs)
    # Negative-x phase in the e^(-i omega t) field convention increases toward the narrow end.
    phase=np.r_[np.cumsum(increments[::-1])[::-1],0.]
    indices=np.searchsorted(s,FRACTIONS)
    return dict(mesh=mesh,positions=s[indices].tolist(),x_um=xs[indices].tolist(),width_um=widths[indices].tolist(),
                index=n[indices].tolist(),vertical_pole_real=iv[indices].real.tolist(),vertical_pole_imag=iv[indices].imag.tolist(),
                phase_to_wide_rad=phase[indices].tolist(),integration_nodes=len(xs))


def main(receipts,cache):
    vendor=ROOT/'docs/verification/v012-grating-commercial-references.json'
    filed=json.loads(vendor.read_bytes())['lumerical']
    m=model(20)
    if set(filed['layers_xyz_bounds_um'])!={'SiO2 TOX','SiO2 BOX','Si substrate'}:
        raise ValueError('Filed stack differs from the model.')
    for medium,name in (('n_si','Si (Silicon) - Palik'),('n_oxide','SiO2 (Glass) - Palik')):
        np.testing.assert_allclose(m[medium]**2,filed['material_epsilon'][name]['real'][2],atol=1e-12,rtol=0)
    section,lo,hi=make_vertical_stack(m,192,-25.5,symmetric=True)
    uniform=slab_index(192,section.tobytes(),lo,hi,continuous_te(m,m['height'],WAVE))
    mapped=2*np.arcsin(temporal_k(1/192)*uniform.real/(2*192))*192/K
    analytical=continuous_te(m,m['height'],WAVE)
    analytic_gate=abs(mapped-analytical)<=.01
    tables={};deltas={};flat={};terminal={}
    for mesh,path in zip((20,22),receipts,strict=True):
        receipt=json.loads(required_report_bytes(path))
        if receipt['settings']['resolution']!=mesh or receipt['settings']['geometry']!='lumerical':
            raise ValueError('Unexpected measured archive.')
        file=path.parent/receipt.get('arrays_file','arrays.npz')
        archive=file if file.exists() else cache/(receipt['arrays_sha256']+'.npz')
        if sha(archive)!=receipt['arrays_sha256']:raise ValueError('Archive changed.')
        with np.load(archive) as d:
            band=np.flatnonzero(d['dev_wavelength_um']==WAVE).item();native=float(d['dev_mode_neff'][band].real)
        mesh_model=model(mesh)
        predicted,_=local_index(mesh_model,mesh,mesh_model['output_x'],mesh_model['guide_width'])
        terminal[str(mesh)]=dict(native_index=native,modal_integral_index=predicted,
                                 signed_difference=predicted-native,within_point_zero_eight=abs(predicted-native)<=.08)
        tables[mesh]=[study(mesh,count) for count in (17,33,65)]
        flat[mesh]=study(mesh,65,constant_width=True)
    for j,n in enumerate((17,33,65)):
        deltas[n]=np.asarray(tables[22][j]['phase_to_wide_rad'])-tables[20][j]['phase_to_wide_rad']
    d=deltas[65]
    zero=np.array(tables[20][2]['phase_to_wide_rad'])-tables[20][2]['phase_to_wide_rad']
    assert (zero==0.).all()
    near_path=ROOT/'docs/verification/finite-fiber-taper-fields.json'
    comparison=next(c for c in json.loads(near_path.read_bytes())['cases'] if c['geometry']=='lumerical' and c['meshes']==[20,22])
    assert all(comparison['qualified']);field=np.array(comparison['relative_to_wide_end_rad'])
    np.testing.assert_allclose(tables[20][2]['x_um'],comparison['sampled_x_um'],rtol=0,atol=1e-12)
    residual=np.angle(np.exp(1j*(d-field)))
    quad=float(np.max(abs(deltas[65]-deltas[33])))
    return dict(protocol_sha256=sha(PROTOCOL),commercial_source=filed['source'],commercial_input_sha256=sha(vendor),
                filed_project_sha256=filed['project_sha256'],layer_bounds_um=filed['layers_xyz_bounds_um'],
                physics='Local outgoing vertical TE0 transfer matrix, symmetric lateral TM effective-index approximation and Yee temporal/longitudinal dispersion. The true nonlinear taper width and stored material values are retained. Tight bend, scattering and curvature coupling are excluded.',
                wavelength_um=WAVE,quadrature_counts=[17,33,65],quadrature_actual_nodes=[r['integration_nodes'] for r in tables[20]],
                local_modes={str(k):v[2] for k,v in tables.items()},terminal_full_vector_comparison=terminal,
                homogeneous_symmetric_slab=dict(mesh=192,analytic=analytical,numeric=mapped,passed=bool(analytic_gate)),
                constant_half_micron_width_differential_rad=(np.array(flat[22]['phase_to_wide_rad'])-flat[20]['phase_to_wide_rad']).tolist(),
                identical_mesh_negative_control_rad=zero.tolist(),mesh_phase_rad=d.tolist(),
                full_3d_centerline_rad=field.tolist(),centerline_receipt_sha256=sha(near_path),residual_rad=residual.tolist(),
                max_quadrature_change_rad=quad,gates=dict(analytic=bool(analytic_gate),quadrature=quad<=.01,terminal=all(x['within_point_zero_eight'] for x in terminal.values()),
                shape=bool(np.all(abs(residual)<=.1))))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('receipts',nargs=2,type=Path)
    cli.add_argument('--cache',type=Path,default=ROOT/'datasets/calibration-arrays');cli.add_argument('--output',required=True,type=Path)
    args=cli.parse_args()
    record=main(args.receipts,args.cache)
    with args.output.open('x') as f:json.dump(record,f,indent=2,allow_nan=False);f.write('\n')
