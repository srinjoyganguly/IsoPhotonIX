"""Full-vector fixed-frequency MPB strip modes on a periodic transverse supercell."""
import math
from pathlib import Path
import platform
import time

import numpy as np

from .mode_area import electric_mode_area


def _vectors(field, shape):
    values = np.asarray(field, dtype=np.complex128)
    if values.size != 3*math.prod(shape):
        raise ValueError('Native MPB vector field differs from its transverse grid.')
    return np.moveaxis(values.reshape(*shape,3),-1,0).copy()


def _bilinear(field, spans, point):
    shape = np.array(field.shape[-2:])
    coordinates = (np.asarray(point)/np.asarray(spans)+.5)*shape
    lower = np.floor(coordinates).astype(int)
    y,z = lower % shape
    yn,zn = (lower+1) % shape
    a,b = coordinates-lower
    return ((1-a)*(1-b)*field[...,y,z]+a*(1-b)*field[...,yn,z]+
            (1-a)*b*field[...,y,zn]+a*b*field[...,yn,zn])


def _overlap(a,b):
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.vdot(a,b).real/norm) if norm else 0.


def _complex_pairs(values):
    return [[float(v.real),float(v.imag)] for v in values]


def acquire(config, output_dir):
    from .strip_mode_geometry import strip_spec
    if (config.get('schema_version'),config.get('study_type'),config.get('solver'),config.get('device')) != (17,'strip-vector-modes','mpb','cpu'):
        raise ValueError('Choose the finite strip full-vector MPB CPU study.')
    physical=strip_spec(config)
    return _solve(physical, output_dir)


def _solve(physical, output_dir, *, subpixel_mesh=3):
    import meep as mp
    from meep import mpb

    if type(subpixel_mesh) is not int or subpixel_mesh not in (1,3,7):
        raise ValueError('Choose a registered MPB subpixel sampling mesh of 1, 3 or 7.')
    started=time.perf_counter()
    width,height=physical['width_um'],physical['height_um']
    core,clad=physical['core_index'],physical['cladding_index']
    ly,lz=physical['span_y_um'],physical['span_z_um']
    wavelength,resolution,family=physical['wavelength_um'],physical['resolution'],physical['family']
    if not (all(math.isfinite(v) and v>0 for v in (width,height,core,clad,ly,lz,wavelength))
            and core>clad and ly>width and lz>height and type(resolution) is int and resolution>0
            and family in ('quasi-TE','quasi-TM')):
        raise ValueError('Invalid transverse strip geometry, polarization or dielectric contrast.')
    target_frequency=1/wavelength
    te=family=='quasi-TE'
    parity=mp.ODD_Y+mp.EVEN_Z if te else mp.EVEN_Y+mp.ODD_Z
    expected=1 if te else 2
    mp.verbosity(0)
    block=mp.Block(center=mp.Vector3(),size=mp.Vector3(mp.inf,width,height),material=mp.Medium(index=core))
    mode=mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0,ly,lz)),geometry=[block],
                        default_material=mp.Medium(index=clad),resolution=resolution,num_bands=1,
                        deterministic=True,tolerance=1e-10,mesh_size=subpixel_mesh)
    raw={}
    points={'centre':(0.,0.),'core_interior':(.17*width,-.13*height),
            'upper_cladding':(0., .25*(lz+height)),'lateral_cladding':(.25*(ly+width),0.)}

    def capture(solver,band):
        # E, H and D share the native eigenvector. A single extra gauge is applied to all three below.
        mpb.fix_efield_phase(solver,band)
        eps=np.asarray(solver.get_epsilon(),dtype=float).squeeze().copy()
        if eps.ndim!=2 or min(eps.shape)<4:
            raise ValueError('The native dielectric does not contain two resolved transverse dimensions.')
        raw['epsilon']=eps
        raw['frequency']=float(solver.freqs[band-1])
        raw['group_velocity']=float(solver.compute_one_group_velocity_component(mp.Vector3(1,0,0),band))
        raw['points']={k:{'position_um':list(point)} for k,point in points.items()}
        for name, getter in (('electric',solver.get_efield),('magnetic',solver.get_hfield),('displacement',solver.get_dfield)):
            raw[name]=_vectors(getter(band,bloch_phase=False),eps.shape)
            for key,(y,z) in points.items():
                value=solver.get_bloch_field_point(mp.Vector3(0,y,z))
                raw['points'][key][name]=np.array([value.x,value.y,value.z],dtype=complex)
        for key,(y,z) in points.items():
            raw['points'][key]['epsilon']=float(solver.get_epsilon_point(mp.Vector3(0,y,z)))

    lower=clad*target_frequency*(1+1e-8)
    upper=core*target_frequency*(1-1e-8)
    guess=(lower+upper)/2
    start_solver=time.perf_counter()
    try:
        k=float(mode.find_k(parity,target_frequency,1,1,mp.Vector3(1,0,0),1e-10,guess,lower,upper,capture)[0])
    except (ValueError,RuntimeError) as exc:
        raise ValueError('MPB did not identify a guided first-band root for this family and transverse domain.') from exc
    solve_seconds=time.perf_counter()-start_solver
    neff=k/target_frequency
    if not lower<=k<=upper or not raw or not(math.isfinite(neff) and clad<neff<core):
        raise ValueError('No finite guided root inside the physical cladding/core interval.')
    e,h,d=[raw[key] for key in ('electric','magnetic','displacement')]
    eps=raw['epsilon']
    if not all(np.isfinite(v).all() for v in (e,h,d,eps)):
        raise ValueError('Nonfinite native vector mode or dielectric.')
    ny,nz=eps.shape
    y_axis=ly*(np.arange(ny)/ny-.5)
    z_axis=lz*(np.arange(nz)/nz-.5)
    area=ly*lz/(ny*nz)
    native_power=.5*np.real(e[1]*np.conj(h[2])-e[2]*np.conj(h[1]))
    flux=float(area*native_power.sum())
    if not np.isfinite(flux) or flux<=0:
        raise ValueError('The native first-band mode does not carry positive integrated forward power.')
    dominant=e[expected]
    anchor=np.unravel_index(np.argmax(abs(dominant)),dominant.shape)
    if abs(dominant[anchor])==0:
        raise ValueError('The selected polarization has no finite phase anchor.')
    factor=np.exp(-1j*np.angle(dominant[anchor]))/math.sqrt(flux)
    e*=factor;h*=factor;d*=factor
    power=.5*np.real(e[1]*np.conj(h[2])-e[2]*np.conj(h[1]))
    intensity=np.sum(abs(e)**2,axis=0)
    fractions=np.sum(abs(e)**2,axis=(1,2))/intensity.sum()
    edge=(abs(y_axis[:,None])>=.4*ly)|(abs(z_axis[None,:])>=.4*lz)
    dominant=e[expected]
    mirror_y=_overlap(dominant,dominant[(-np.arange(ny))%ny,:])
    mirror_z=_overlap(dominant,dominant[:,(-np.arange(nz))%nz])
    stored_points={};max_field=0.;max_epsilon=0.
    for name,point in points.items():
        info=raw['points'][name]
        record={'position_um':list(point),'epsilon':info['epsilon']}
        for key,array in (('electric',e),('magnetic',h),('displacement',d)):
            native=info[key]*factor
            archive=_bilinear(array,(ly,lz),point)
            scale=np.max(abs(array),axis=(1,2))
            error=float(np.max(abs(native-archive)/np.maximum(scale,1e-30)))
            record[key+'_re_im']=_complex_pairs(native);record[key+'_relative_interpolation_error']=error
            max_field=max(max_field,error)
        expected_eps=core**2 if name in ('centre','core_interior') else clad**2
        max_epsilon=max(max_epsilon,abs(info['epsilon']-expected_eps))
        stored_points[name]=record
    energy=.25*area*np.sum(np.real(np.sum(e.conj()*d,axis=0))+np.sum(abs(h)**2,axis=0))
    if not np.isfinite(energy) or energy<=0:
        raise ValueError('The native electric displacement and magnetic fields have invalid total energy.')
    energy_velocity=float(area*power.sum()/energy)
    residual=abs(raw['frequency']/target_frequency-1)
    edge_fraction=float(intensity[edge].sum()/intensity.sum())
    checks={'fixed_frequency':residual<=1e-7,'expected_polarization':fractions[expected]>.5,
            'mirror_y':mirror_y>=.97,'mirror_z':mirror_z>=.97,'low_supercell_edge_intensity':edge_fraction<=.005,
            'physical_material_samples':max_epsilon<=1e-5,'physical_field_samples':max_field<=1e-6,
            'group_energy_velocity':abs(energy_velocity-raw['group_velocity'])<=.005}
    reasons=[key for key,value in checks.items() if not value]
    metrics={'n_eff':neff,'beta_rad_per_um':2*np.pi*k,'frequency_per_um':raw['frequency'],
             'relative_frequency_residual':residual,'mode_area_um2':float(electric_mode_area(e,np.full(eps.shape,area))),
             'power_integral':float(area*power.sum()),'electric_component_fraction':fractions.tolist(),
             'edge_intensity_fraction':edge_fraction,'dominant_even_overlap_y':mirror_y,'dominant_even_overlap_z':mirror_z,
             'native_group_velocity_over_c':raw['group_velocity'],'energy_velocity_over_c':energy_velocity,
             'point_max_relative_field_error':max_field,'point_max_dielectric_error':max_epsilon,
             'native_power_before_normalization':flux,'anchor_yz_index':[int(i) for i in anchor],
             'qualified':not reasons,'qualification_reasons':reasons}
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'arrays.npz',y_um=y_axis,z_um=z_axis,epsilon=eps,
                        electric=e,magnetic=h,displacement=d,power_x=power)
    return {'solver':'mpb','device':'cpu','actual_device':'CPU','device_name':'CPU','dimensions':'2D cross-section',
            'versions':{'meep':mp.__version__,'mpb':'.'.join(map(str,mpb.__version__)),'numpy':np.__version__,'python':platform.python_version()},
            'reference_method':'Full-vector Hermitian Maxwell plane-wave expansion, transverse periodic supercell, fixed-frequency first parity band.',
            'mesh_size':subpixel_mesh,'grid_shape_yz':[ny,nz],'span_yz_um':[ly,lz],'point_samples':stored_points,
            'normalization':'Forward x-directed 0.5 Re(E×H*) integrated to one MPB power unit. One shared E/D/H gauge has real positive dominant E at its maximum.',
            'phase_convention':'exp(i beta x - i omega t), x=0 section; component order Ex,Ey,Ez and Hx,Hy,Hz on identical y,z nodes.',
            'metrics':metrics,'timings':{'native_solve_s':solve_seconds,'total_s':time.perf_counter()-started}}
