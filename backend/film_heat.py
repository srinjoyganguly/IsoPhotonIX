"""One-way 1D steady conduction driven by measured harmonic optical absorption."""
import math
import numpy as np

from .geometry_draft import evaluate_material


def steady_conduction(thickness_m, generation_w_m3, conductivity, front_k, rear_k):
    """Integrate Fourier's law exactly for piecewise-constant generation on equal cells.

    Flux is positive in the +z direction inside the material. The reported outward
    fluxes at the front and rear therefore have opposite sign conventions.
    """
    q=np.asarray(generation_w_m3,dtype=float)
    if (q.ndim!=1 or not len(q) or not np.isfinite(q).all() or np.any(q<0)
            or not all(math.isfinite(x) for x in (thickness_m,conductivity,front_k,rear_k))
            or min(thickness_m,conductivity,front_k,rear_k)<=0):
        raise ValueError('Positive finite film dimensions, conductivity, face temperatures and finite nonnegative heat generation are required.')
    h=thickness_m/len(q);mid=(np.arange(len(q))+.5)*h
    flux_front=(conductivity*(front_k-rear_k)-np.sum(q*h*(thickness_m-mid)))/thickness_m
    flux_faces=flux_front+np.r_[0.,np.cumsum(q*h)]
    temp_faces=front_k-np.r_[0.,np.cumsum(flux_faces[:-1]*h+q*h*h/2)]/conductivity
    temp_mid=temp_faces[:-1]-(flux_faces[:-1]*h/2+q*h*h/8)/conductivity
    return {'heat_face_temperature_k':temp_faces,'heat_mid_temperature_k':temp_mid,
            'heat_flux_plus_z_w_m2':flux_faces}


def derive(config,raw):
    """Reconstruct power density without fitting the integral to net face flux."""
    settings=config['heat_flow'];i=settings['wavelength_index'];wave=float(raw['wavelength_um'][i])
    film=config['geometry']['objects'][0];thickness=film['size']['z']
    material=next(m for m in config['geometry']['materials'] if m['id']==film['material_id'])
    nk=evaluate_material(material,min(config['wavelength_max_um'],max(config['wavelength_min_um'],wave)))
    eps=complex(nk['n'],nk['k'])**2
    z=np.asarray(raw['heat_dft_z_um']);mid=np.asarray(raw['heat_dft_mid']);late=np.asarray(raw['heat_dft_final'])
    nominal=max(1,int(round(thickness*config['resolution'])))
    face_z=np.linspace(-thickness/2,thickness/2,nominal+1);z_mid=(face_z[1:]+face_z[:-1])/2
    if not (z.ndim==1 and len(z)>=3 and z.shape==mid.shape==late.shape and mid.dtype.kind==late.dtype.kind=='c'
            and np.all(np.isfinite(z)) and np.all(np.isfinite(late)) and np.all(np.isfinite(mid))
            and np.all(np.diff(z)>0) and z[0]<=z_mid[0] and z[-1]>=z_mid[-1]):
        raise ValueError('Spatial complex DFT samples do not cover the physical film.')
    inc=complex(raw['reference_dft_final'][0,i])
    if abs(inc)<=np.finfo(float).tiny:raise ValueError('Incident amplitude is zero at the heating wavelength.')
    field=np.interp(z_mid,z,late/ inc)
    drift=float(np.max(abs(late-mid))/abs(inc))
    loss_per_um=(2*np.pi/wave)*eps.imag*np.abs(field)**2
    absorbed=float(np.sum(loss_per_um)*(thickness/nominal))
    measured=float(1-raw['flux_R'][i]-raw['flux_T'][i]);error=abs(absorbed-measured)
    heat=loss_per_um*settings['irradiance_w_m2']*1e6
    reasons=[]
    if not bool(raw['valid_bin'][i]):reasons.append('unqualified spectral source or face monitors')
    if drift>1e-5:reasons.append('spatial DFT still evolving')
    if not 0<=measured<=1:reasons.append('face absorptance outside passive bounds')
    if measured<1e-6:reasons.append('face absorption is below the resolved power floor')
    relative=error/abs(measured) if measured!=0 else None
    if relative is None or relative>.03:reasons.append('relative power residual exceeds 3 percent')
    if error>.01:reasons.append('integrated absorption differs from independent face flux by more than 0.01')
    arrays={'heat_z_um':z_mid,'heat_face_z_um':face_z,'heat_relative_e':field,
            'heat_absorption_per_um':loss_per_um,'heat_generation_w_m3':heat}
    summary={'qualified':not reasons,'reasons':reasons,'wavelength_index':i,'wavelength_um':wave,
            'integrated_absorptance':absorbed,'flux_absorptance':measured,'absolute_power_residual':error,
            'relative_power_residual':relative,'max_relative_power_residual':.03,'min_resolved_absorptance':1e-6,
            'spatial_dft_change':drift,'max_spatial_dft_change':1e-5,'max_absorptance_residual':.01,
            'absorbed_w_m2':absorbed*settings['irradiance_w_m2'],
            'assumptions':'Steady scalar conduction through the film only, fixed face temperatures, local conversion of all measured electromagnetic loss to heat, no optical feedback.'}
    if not reasons:
        thermal=steady_conduction(thickness*1e-6,heat,settings['conductivity_w_m_k'],
            settings['front_temperature_k'],settings['rear_temperature_k'])
        arrays.update(thermal);outflux=[-float(thermal['heat_flux_plus_z_w_m2'][0]),float(thermal['heat_flux_plus_z_w_m2'][-1])]
        summary.update(outward_face_flux_w_m2=outflux,heat_balance_w_m2=sum(outflux)-summary['absorbed_w_m2'])
    if any(not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('Nonfinite optical absorption or temperature profile.')
    return arrays,summary


def validate_heat_arrays(config,raw):
    arrays,summary=derive(config,raw)
    for k,v in arrays.items():
        if k not in raw or raw[k].shape!=v.shape or not np.allclose(raw[k],v,rtol=1e-11,atol=1e-11):
            raise ValueError('Saved thermal result differs from native measured harmonic fields or heat balance.')
    for key in ('heat_face_temperature_k','heat_mid_temperature_k','heat_flux_plus_z_w_m2'):
        if (key in raw)!=summary['qualified']:
            raise ValueError('Saved temperature contradicts optical closure qualification.')
    return summary


def heat_response(config,raw):
    summary=validate_heat_arrays(config,raw)
    result={**summary,'settings':config['heat_flow'],'z_um':raw['heat_z_um'].tolist(),
            'native_z_um':raw['heat_dft_z_um'].tolist(),'native_ex_real':raw['heat_dft_final'].real.tolist(),
            'native_ex_imag':raw['heat_dft_final'].imag.tolist(),'face_z_um':raw['heat_face_z_um'].tolist(),
            'absorption_per_um':raw['heat_absorption_per_um'].tolist(),'generation_w_m3':raw['heat_generation_w_m3'].tolist()}
    if summary['qualified']:
        result.update(face_temperature_k=raw['heat_face_temperature_k'].tolist(),
            mid_temperature_k=raw['heat_mid_temperature_k'].tolist(),flux_plus_z_w_m2=raw['heat_flux_plus_z_w_m2'].tolist())
    return result
