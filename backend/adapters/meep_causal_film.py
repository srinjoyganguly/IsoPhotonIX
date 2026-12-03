"""One broadband pulse in vacuum, then the same pulse through a finite passive Lorentz film."""
import math
from pathlib import Path
import platform
import time

import numpy as np

C_UM_PER_FS=.299792458
LEFT,RIGHT,SOURCE=-1.5,1.5,-2.25


def film_fill(z, thickness, pitch):
    """Fraction of the tangential electric dual cell occupied by the physical z film."""
    low = max(z-pitch/2, -thickness/2)
    high = min(z+pitch/2, thickness/2)
    return max(0., min(1., (high-low)/pitch))


def run(config,output_dir):
    import meep as mp
    if (config.get('study_type'),config.get('solver'),config.get('device'))!=('causal-film-1d','meep','cpu'):
        raise ValueError('The causal film requires the native Meep CPU oscillator route.')
    scene=config['geometry'];film=scene['objects'][0]
    material=next(m for m in scene['materials'] if m['id']==film['material_id'])
    thickness=film['size']['z'];resolution=config['resolution']
    size=scene['domain']['z'];pml=config['pml_um']
    fmin,fmax=1/config['wavelength_max_um'],1/config['wavelength_min_um']
    n=config['frequency_points'];fc=(fmin+fmax)/2;fw=fmax-fmin
    frequencies=np.linspace(fmin,fmax,n)[::-1]
    after=config['after_source_fs']*C_UM_PER_FS
    def medium_at_fraction(fill):
        return mp.Medium(epsilon=1.+fill*(material['epsilon_inf']-1.),E_susceptibilities=[
            mp.LorentzianSusceptibility(frequency=p['resonance_per_um'],gamma=p['gamma_per_um'],sigma=fill*p['delta_epsilon'])
            for p in material['poles']])
    medium=medium_at_fraction(1.)
    sampling=config.get('interface_sampling','native-block')
    if sampling not in ('native-block','tangential-cell-average'):
        raise ValueError('Unsupported normal-incidence film interface sampling.')
    from functools import lru_cache
    cached_medium=lru_cache(maxsize=16)(medium_at_fraction)
    def tangential_medium(point):
        fill=film_fill(point.z,thickness,1/resolution)
        if fill<=1e-13:return mp.air
        if fill>=1.-1e-13:return medium
        return cached_medium(fill)

    started=time.perf_counter()
    def measure(device,incident_flux=None):
        begin=time.perf_counter()
        if device and sampling=='tangential-cell-average':
            geometry_args={'default_material':tangential_medium,'extra_materials':[medium],'eps_averaging':False}
        else:
            geometry_args={'geometry':[mp.Block(center=mp.Vector3(),size=mp.Vector3(mp.inf,mp.inf,thickness),material=medium)] if device else []}
        sim=mp.Simulation(dimensions=1,cell_size=mp.Vector3(z=size),resolution=resolution,**geometry_args,
            boundary_layers=[mp.PML(pml)],sources=[mp.Source(mp.GaussianSource(fc,fwidth=2*fw,cutoff=6.),
                                        component=mp.Ex,center=mp.Vector3(z=SOURCE))])
        try:
            monitors=[sim.add_dft_fields([mp.Ex],fc,fw,n,center=mp.Vector3(z=z),size=mp.Vector3(),decimation_factor=1)
                      for z in (LEFT,RIGHT)]
            flux=[sim.add_flux(fc,fw,n,mp.FluxRegion(center=mp.Vector3(z=z),direction=mp.Z),decimation_factor=1)
                  for z in (LEFT,RIGHT)]
            heat=config.get('heat_flow')
            spatial=None
            if device and heat:
                # Two cells of padding on both sides retain the native coordinates needed
                # to interpolate every physical film midpoint for fractional grid registration.
                spatial=sim.add_dft_fields([mp.Ex],frequencies[heat['wavelength_index']],0.,1,
                    center=mp.Vector3(),size=mp.Vector3(z=thickness+4/resolution),decimation_factor=1)
            if incident_flux is not None:sim.load_minus_flux_data(flux[0],incident_flux)
            def sample():
                return np.asarray([[complex(np.asarray(sim.get_dft_array(m,mp.Ex,i)).item()) for i in range(n)]
                                   for m in monitors])[:,::-1]
            print('FILM_STAGE='+('film' if device else 'vacuum_reference'),flush=True)
            sim.run(until_after_sources=after/2)
            early=sample()
            heat_raw={}
            if spatial is not None:
                heat_raw['heat_dft_mid']=np.array(sim.get_dft_array(spatial,mp.Ex,0))
            sim.run(until=after/2)
            final=sample()
            if spatial is not None:
                heat_raw['heat_dft_final']=np.array(sim.get_dft_array(spatial,mp.Ex,0))
                heat_raw['heat_dft_z_um']=np.array(sim.get_array_metadata(dft_cell=spatial)[2])
            z=sim.get_array_metadata(center=mp.Vector3(),size=mp.Vector3(z=size))[2]
            field=sim.get_array(center=mp.Vector3(),size=mp.Vector3(z=size),component=mp.Ex)
            epsilon=sim.get_array(center=mp.Vector3(),size=mp.Vector3(z=size),component=mp.Dielectric)
            return {'heat_raw':heat_raw,'field':field,'epsilon':epsilon,'z_um':z,'mid':early,'late':final,
                    'flux':np.array([mp.get_fluxes(m) for m in flux])[:,::-1],
                    'incident_flux':None if device else sim.get_flux_data(flux[0]),
                    'steps':int(sim.fields.t),'time_fs':sim.meep_time()/C_UM_PER_FS,'wall_seconds':time.perf_counter()-begin}
        finally:sim.reset_meep()
    ref=measure(False);dev=measure(True,ref.pop('incident_flux'))
    wave=1/frequencies;k=2*np.pi*frequencies
    ref_field,film_field=ref['late'],dev['late']
    strong=np.all(abs(ref_field)**2 > np.max(abs(ref_field)**2,axis=1)[:,None]*1e-6,axis=0)
    drift=np.max(np.maximum(abs(ref_field-ref['mid']),abs(film_field-dev['mid']))/
                 np.maximum(abs(ref_field),np.finfo(float).tiny),axis=0)
    valid=strong&(drift<=1e-5)&(ref['flux']>0).all(axis=0)
    r=(film_field[0]-ref_field[0])/ref_field[0]*np.exp(-2j*k*(-thickness/2-LEFT))
    t=film_field[1]/ref_field[1]*np.exp(1j*k*thickness)
    R,T=abs(r)**2,abs(t)**2
    flux_R=-dev['flux'][0]/ref['flux'][0];flux_T=dev['flux'][1]/ref['flux'][1]
    if not all(np.isfinite(a).all() for a in (r,t,flux_R,flux_T,drift,dev['field'])):
        raise ValueError('Film measurement contains nonfinite native data.')
    raw=dict(field=dev['field'],epsilon=dev['epsilon'],z_um=dev['z_um'],
            wavelength_um=wave,frequency_per_um=frequencies,r=r,t=t,R=R,T=T,A=1-R-T,
            flux_R=flux_R,flux_T=flux_T,drift=drift,valid_bin=valid,
            reference_dft_mid=ref['mid'],reference_dft_final=ref_field,film_dft_mid=dev['mid'],film_dft_final=film_field,
            reference_flux=ref['flux'],film_flux=dev['flux'])
    heat_summary={}
    if config.get('heat_flow'):
        from ..film_heat import derive
        raw.update(dev['heat_raw'])
        thermal,summary=derive(config,raw)
        raw.update(thermal);heat_summary['heat_flow']=summary
    np.savez_compressed(Path(output_dir)/'arrays.npz',**raw)
    return {**heat_summary,'solver':'Meep','actual_device':'CPU','device':'cpu','device_name':'CPU','dimensions':1,'field_component':'Ex',
            'field_shape':list(dev['field'].shape),'field_time_fs':dev['time_fs'],'actual_duration_fs':dev['time_fs'],
            'time_steps':dev['steps'],'resolution':resolution,'grid_cells':round(size*resolution),
            'versions':{'meep':mp.__version__,'numpy':np.__version__,'python':platform.python_version()},
            'field_units':'Arbitrary electric-field units','phase_convention':'exp(-iωt); r at front face; t from front face to rear face; +z incidence',
            'stage_records':{s:{k:d[k] for k in ('steps','time_fs','wall_seconds')} for s,d in [('reference',ref),('film',dev)]},
            'source_z_um':SOURCE,'monitors_z_um':[LEFT,RIGHT],'face_z_um':[-thickness/2,thickness/2],
            'thresholds':{'max_dft_change':1e-5,'min_reference_power_fraction':1e-6},
            'material_record':material,'interface_sampling':sampling,'epsilon_note':'Stored Meep Dielectric sample is high-frequency epsilon; frequency-dependent permittivity is reconstructed from the declared native Lorentz poles.',
            'total_seconds':time.perf_counter()-started}
