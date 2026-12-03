"""Independently exercise the sampled Fourier field, exterior phase conventions and grazing admission."""
from pathlib import Path
import argparse
import json
import math
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.periodic import PeriodicTE,field_axes,solve_periodic


def periodic_test(polarization):
    cfg=dict(period_um=1.56,top_index=1.22,bottom_index=1.62,incidence_deg=27.,device='cpu',
             wavelength_um=[1.23],half_orders=17,layers=[dict(thickness_um=.21,ridge_index=2.37,groove_index=1.15,fill=.42,centre_fraction=-.08),
                                                      dict(thickness_um=.19,ridge_index=1.85,groove_index=1.15,fill=.55,centre_fraction=.16)])
    cfg['study_type']='periodic-'+polarization
    key='electric' if polarization=='te' else 'magnetic'
    def solve(c):
        out=solve_periodic(c);r=out['samples'][0];assert r['valid'],r.get('reason')
        f=r['field_profile']
        return np.array(out['orders']),np.array(f['x_um']),np.array(f['depth_um']),np.array(f[key+'_real'])+1j*np.array(f[key+'_imag']),r
    def amp(r,k):return np.array(r[k+'_real'])+1j*np.array(r[k+'_imag'])
    orders,x,z,E,r=solve(cfg)
    k0=2*np.pi/cfg['wavelength_um'][0];kx0=k0*cfg['top_index']*np.sin(np.deg2rad(cfg['incidence_deg']));period=cfg['period_um']
    modes=np.exp(1j*np.outer(x,kx0+2*np.pi*orders/period))
    errs={'Bloch_edges':float(np.max(abs(E[:,-1]-E[:,0]*np.exp(1j*kx0*period)))),
          'front_scalar_trace':float(np.max(abs(E[0]-np.exp(1j*kx0*x)-modes@amp(r,'r')))),
          'rear_scalar_trace':float(np.max(abs(E[-1]-modes@amp(r,'t'))))}
    count=len(x)-1
    offset_steps=9;shift_frac=offset_steps/count
    shifted={**cfg,'layers':[{**l,'centre_fraction':l['centre_fraction']+shift_frac} for l in cfg['layers']]}
    _,x2,z2,E2,r2=solve(shifted);assert np.array_equal(x2,x) and np.array_equal(z2,z)
    u=E[:,:-1]*np.exp(-1j*kx0*x[:-1]);uv=E2[:,:-1]*np.exp(-1j*kx0*x[:-1])
    errs['lateral_envelope_translation']=float(np.max(abs(uv-np.roll(u,offset_steps,axis=1))))
    for name in ('r','t'):
        errs['translated_'+name]=float(np.max(abs(amp(r2,name)-amp(r,name)*np.exp(-2j*np.pi*orders*shift_frac))))
    theta=np.arcsin(-kx0/(k0*cfg['bottom_index']))
    reverse={**cfg,'bottom_index':cfg['top_index'],'top_index':cfg['bottom_index'],'incidence_deg':float(np.rad2deg(theta)),'layers':list(reversed(cfg['layers']))}
    _,_,_,_,back=solve(reverse)
    q_top=cfg['top_index']*math.cos(math.radians(cfg['incidence_deg']));q_bottom=cfg['bottom_index']*math.cos(theta)
    y_top=q_top/(cfg['top_index']**2 if polarization=='tm' else 1.)
    y_bottom=q_bottom/(cfg['bottom_index']**2 if polarization=='tm' else 1.)
    centre=cfg['half_orders']
    errs['power_normalized_reciprocal_t00']=float(abs(amp(r,'t')[centre]*math.sqrt(y_bottom/y_top)-amp(back,'t')[centre]*math.sqrt(y_top/y_bottom)))
    # Inside one asymmetric film use the two independently solved Fresnel travelling waves.
    n=2.1;d=.34;uniform={**cfg,'layers':[dict(thickness_um=d,ridge_index=n,groove_index=n,fill=.7)]}
    _,ux,uz,field,_=solve(uniform);q1=np.sqrt(n*n-(kx0/k0)**2)
    y1=q1/(n**2 if polarization=='tm' else 1.)
    r01=(y_top-y1)/(y_top+y1);r12=(y1-y_bottom)/(y1+y_bottom)
    advance=np.exp(1j*k0*q1*d);forward=(1+r01)/(1+r01*r12*advance**2)
    backward=forward*r12*advance**2
    reference=(forward*np.exp(1j*k0*q1*uz)+backward*np.exp(-1j*k0*q1*uz))[:,None]*np.exp(1j*kx0*ux)[None,:]
    errs['uniform_Fresnel_all_spatial_samples']=float(np.max(abs(field-reference)))
    assert max(errs.values())<1e-10,errs
    # At a true Wood anomaly, order +1 grazes independently of any decimal mesh.
    bad=[]
    for n in (1.,1.22,1.44,1.7,2.13):
        for theta in (12.,20.,28.,30.,45.,55.):
            lam=1.55
            p=float(lam/(n*(1-np.sin(np.deg2rad(theta)))))
            cfg2={**cfg,'top_index':n,'bottom_index':n,'incidence_deg':theta,'period_um':p,'half_orders':22,'wavelength_um':[lam]}
            row=solve_periodic(cfg2)['samples'][0]
            if row['valid']:bad.append({'index':n,'angle_deg':theta,'period_um':p})
    limits={**cfg,'half_orders':63,'layers':[cfg['layers'][0]]}
    constrained=PeriodicTE.model_validate(limits)
    gx,gz=field_axes(constrained,cfg['wavelength_um'][0])
    qx=constrained.half_orders+abs(kx0)*period/(2*np.pi)
    assert (len(gx)-1)/qx>=8 and gx[0]==-period/2 and gx[-1]==period/2
    faces=np.r_[0.,np.cumsum([l['thickness_um'] for l in cfg['layers']])]
    assert all(np.count_nonzero(np.isclose(z,face,rtol=0,atol=1e-14))==1 for face in faces)
    # A thick, high-index uniform film has short physical oscillations and many evanescent harmonics.
    thick={**limits,'incidence_deg':0.,'top_index':1.,'bottom_index':1.,'wavelength_um':[.19],
           'layers':[dict(thickness_um=25.,ridge_index=8.,groove_index=8.,fill=1.)]}
    capped=solve_periodic(thick)['samples'][0]
    assert capped['valid'] and 'field_profile' not in capped and '160,000' in capped['field_reason'],capped
    assert abs(1-capped['R']-capped['T'])<1e-10
    sampling=dict(highest_order=63,highest_order_grid_shape=[len(gz),len(gx)],
        lateral_samples_per_fastest_period=(len(gx)-1)/qx,all_layer_faces_um=faces.tolist(),
        thick_film_spectrum_valid=capped['valid'],thick_film_field_reason=capped['field_reason'],
        thick_film_power_residual=abs(1-capped['R']-capped['T']))
    return {'sampling':sampling,'field_component':'Ey' if polarization=='te' else 'Hy','case':cfg,'max_absolute_errors':errs,
            'threshold':1e-10,'native_field_shape':list(E.shape),'exact_oblique_cutoff_trials':30,'incorrectly_qualified_cutoffs':bad,
            'scope':'Independent physical front/rear tangential scalar amplitudes, lateral Bloch/translation of the full complex field and reciprocity after admittance normalization. Independent Fresnel reconstruction inside a single oblique film. All calculations use NumPy CPU.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--receipt',type=Path);a=p.parse_args()
    cases={p:periodic_test(p) for p in ('te','tm')}
    report={'schema':'isophotonix-periodic-cpu-field-invariants-v1','cases':cases}
    print(json.dumps({p:{'max_errors':r['max_absolute_errors'],'incorrectly_qualified_cutoffs':len(r['incorrectly_qualified_cutoffs'])} for p,r in cases.items()}))
    if a.receipt:a.receipt.write_text(json.dumps(report,indent=2,allow_nan=False)+chr(10))
    if any(r['incorrectly_qualified_cutoffs'] for r in cases.values()):raise SystemExit(1)
