"""Read and audit the measured causal-film fields separately from its analytical reference."""
import json
from pathlib import Path

import numpy as np

from .geometry_draft import evaluate_material
from .thin_film import _sample


def validate_arrays(output,config):
    with np.load(Path(output)/'arrays.npz',allow_pickle=False) as data:
        a={k:data[k] for k in data}
    n=config['frequency_points']
    for name in ('r','t','R','T','A','drift','valid_bin','wavelength_um','frequency_per_um','flux_R','flux_T'):
        if a[name].shape!=(n,):raise ValueError(f'Causal-film array {name} has incorrect sample dimensions.')
    for name in ('reference_dft_mid','reference_dft_final','film_dft_mid','film_dft_final','reference_flux','film_flux'):
        if a[name].shape!=(2,n):raise ValueError('Both spectral probe planes must be retained for each stage.')
    if any(not np.isfinite(v).all() for v in a.values()) or a['valid_bin'].dtype.kind!='b':
        raise ValueError('Nonfinite causal-film samples or invalid mask.')
    if not (a['field'].ndim==1 and a['z_um'].shape==a['field'].shape==a['epsilon'].shape and len(a['field'])>2 and
            np.all(np.diff(a['z_um'])>0)):
        raise ValueError('Finite one-dimensional field, material and physical z samples must agree.')
    exact=np.linspace(1/config['wavelength_max_um'],1/config['wavelength_min_um'],n)[::-1]
    if not np.allclose(a['frequency_per_um'],exact,atol=1e-14,rtol=0.) or not np.allclose(a['wavelength_um'],1/exact):
        raise ValueError('Stored film spectrum differs from its requested frequencies.')
    ref=a['reference_dft_final'];dev=a['film_dft_final']
    if any(a[k].dtype.kind!='c' for k in ('r','t','reference_dft_mid','reference_dft_final','film_dft_mid','film_dft_final')):
        raise ValueError('Measured fields and transfer amplitudes must preserve phase.')
    d=config['geometry']['objects'][0]['size']['z'];factor=2j*np.pi*exact
    r=(dev[0]-ref[0])/ref[0]*np.exp(-2*factor*(1.5-d/2))
    t=dev[1]/ref[1]*np.exp(factor*d)
    drift=np.max(np.maximum(abs(ref-a['reference_dft_mid']),abs(dev-a['film_dft_mid']))/abs(ref),axis=0)
    valid=(np.all(abs(ref)**2>np.max(abs(ref)**2,axis=1)[:,None]*1e-6,axis=0)&
           (drift<=1e-5)&(a['reference_flux']>0).all(axis=0))
    checks={'r':r,'t':t,'R':abs(r)**2,'T':abs(t)**2,'A':1-abs(r)**2-abs(t)**2,'drift':drift,
            'flux_R':-a['film_flux'][0]/a['reference_flux'][0],'flux_T':a['film_flux'][1]/a['reference_flux'][1]}
    if not all(np.allclose(a[k],v,atol=1e-12,rtol=1e-10) for k,v in checks.items()) or not np.array_equal(valid,a['valid_bin']):
        raise ValueError('Saved causal-film ratios or masks disagree with original measured reference and device DFT arrays.')
    if config.get('heat_flow'):
        from .film_heat import validate_heat_arrays
        validate_heat_arrays(config,a)
    return a


def film_response(output):
    path=Path(output)
    m=json.loads((path/'metadata.json').read_bytes());cfg=m['config']
    a=validate_arrays(path,cfg);valid=a['valid_bin']
    film=cfg['geometry']['objects'][0];material=next(x for x in cfg['geometry']['materials'] if x['id']==film['material_id'])
    sampled=[]
    for w in a['wavelength_um']:
        model=evaluate_material(material,min(cfg['wavelength_max_um'],max(cfg['wavelength_min_um'],float(w))))
        sampled.append(_sample(w,model['n'],model['k'],film['size']['z'],1.,1.))
    ref={k:np.asarray([v[k] for v in sampled]) for k in ('r','t','R','T','A')}
    def native(v):return [float(x) if ok else None for x,ok in zip(v,valid)]
    measured={k:native(a[k]) for k in ('R','T','A','flux_R','flux_T')}
    analytic={k:ref[k].tolist() for k in ('R','T','A')}
    phases={}
    for key in ('r','t'):
        measured.update({key+'_real':native(a[key].real),key+'_imag':native(a[key].imag)})
        analytic.update({key+'_real':ref[key][:,0].tolist(),key+'_imag':ref[key][:,1].tolist()})
        phases[key]=(valid & (abs(a[key])>1e-8)&(np.hypot(ref[key][:,0],ref[key][:,1])>1e-8)).tolist()
    extra={}
    if cfg.get('heat_flow'):
        from .film_heat import heat_response
        extra['heat_flow']=heat_response(cfg,a)
    return {**extra,'wavelength_um':a['wavelength_um'].tolist(),'valid_bin':valid.tolist(),'measured':measured,'analytic':analytic,
            'field_profile':{'z_um':a['z_um'].tolist(),'ex':a['field'].tolist(),'epsilon_inf':a['epsilon'].tolist(),'time_fs':m['field_time_fs']},
            'phase_valid':phases,'phase_floor':1e-8,'dft_drift':a['drift'].tolist(),'thresholds':m['thresholds'],
            'phase_convention':m['phase_convention'],'metadata':m}
