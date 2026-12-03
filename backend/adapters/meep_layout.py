"""Meep Maxwell evolution of the common staircase permittivity field."""
from functools import lru_cache
import math
import platform
import time
from pathlib import Path

import numpy as np
from ..layout_grid import rasterize
from ..geometry_draft import evaluate_material
from ..voxel_material import cuboid_ranges, native_cuboids, native_medium
from .meep3d_adapter import C_UM_PER_FS
from ..volume import validate_volume


def centered_permittivity(epsilon, resolution):
    """Interpolate the same cell-centred raster at Meep's physical sample points."""
    @lru_cache(maxsize=1024)
    def stencil(coordinate, count):
        u = min(max(coordinate * resolution + count / 2 - .5, 0.), count - 1.)
        i = math.floor(u)
        return i, min(i + 1, count - 1), u - i

    def sample(point):
        i, ip, a = stencil(point.x, epsilon.shape[0])
        j, jp, b = stencil(point.y, epsilon.shape[1])
        k, kp, c = stencil(point.z, epsilon.shape[2])
        # Use Python floats for the callback's double-precision interpolation.
        e00 = (1-a)*float(epsilon[i,j,k]) + a*float(epsilon[ip,j,k])
        e10 = (1-a)*float(epsilon[i,jp,k]) + a*float(epsilon[ip,jp,k])
        e01 = (1-a)*float(epsilon[i,j,kp]) + a*float(epsilon[ip,j,kp])
        e11 = (1-a)*float(epsilon[i,jp,kp]) + a*float(epsilon[ip,jp,kp])
        return (1-c)*((1-b)*e00+b*e10) + c*((1-b)*e01+b*e11)
    return sample


def run(config, output_dir):
    if (config.get('schema_version'),config.get('study_type'),config.get('solver'),config.get('device')) != (6,'layout-3d','meep','cpu'):
        raise ValueError('Select Meep CPU for a finite-layout field study.')
    import meep as mp
    started = time.perf_counter()
    scene = config['geometry']
    materials = {m['id']:m for m in scene.get('materials', [])}
    causal = any(materials.get(o.get('material_id'),{}).get('model')=='lorentz' for o in scene['objects'])
    tensor=any(materials.get(o.get('material_id'),{}).get('model')=='uniaxial' for o in scene['objects'])
    native_materials=causal or tensor
    if native_materials:
        spec, axes, epsilon, labels = rasterize(config, include_labels=True)
    else:
        spec, axes, epsilon = rasterize(config)
    counts = spec['grid']
    d = [spec['domain'][a] for a in 'xyz']
    resolution = config['resolution']
    # The callback supplies the saved piecewise-constant voxel model to the
    # native Yee update. get_array(Dielectric) reports Meep's sampled material.
    def eps_at(point):
        i = math.floor(point.x*resolution + counts[0]/2 + 1e-10)
        j = math.floor(point.y*resolution + counts[1]/2 + 1e-10)
        k = math.floor(point.z*resolution + counts[2]/2 + 1e-10)
        if 0 <= i < counts[0] and 0 <= j < counts[1] and 0 <= k < counts[2]:
            return float(epsilon[i,j,k])
        return config['cladding_index']**2

    sampling = 'Cell-centre staircase, no subpixel smoothing. epsilon is the native sampled Meep dielectric; design_epsilon records the input grid.'
    if config.get('interface_sampling') == 'yee-average':
        eps_at = centered_permittivity(epsilon, resolution)
        sampling = 'Trilinear interpolation of input voxels at native Meep sample positions. epsilon is the sampled Meep dielectric; design_epsilon records the input grid.'
    wavelength = config['wavelength_um']
    def current(t):
        return -math.cos(2*math.pi*t/wavelength) * min(1., max(0.,t/(4*wavelength)))
    point = mp.Vector3(*(spec['source_um'][a] for a in 'xyz'))
    mp.verbosity(0)
    material_args = {'epsilon_func':eps_at}
    if native_materials:
        media = {}
        for i,obj in enumerate(scene['objects'],1):
            material = materials.get(obj.get('material_id'),{})
            media[i] = native_medium(mp, material) if material.get('model') in ('lorentz','uniaxial') else mp.Medium(index=obj['refractive_index'])
        ranges = cuboid_ranges(labels)
        half_open=config.get('interface_sampling')=='yee-half-open'
        spec['native_cuboid_total_padding_cells'] = 1e-10 if len(ranges)>1 and not half_open else 0.
        if half_open:spec['native_cuboid_face_tie_shift_cells']=-1e-7
        material_args = {'geometry':native_cuboids(mp, ranges, counts, resolution, media, half_open=half_open),
                         'default_material':mp.Medium(index=config['cladding_index'])}
        sampling = ('Native passive Lorentz polarization in disjoint cell-centre cuboids. '
                    'Material labels preserve individual oscillator strengths. epsilon and design_epsilon record epsilon_inf.')
        if half_open:
            sampling += ' Electric update sites on each shared voxel face use the higher-index voxel.'
        if tensor:
            sampling=('Disjoint labeled cell-center cuboids with native dielectric tensors. The scalar Dielectric view is '
                      '3/trace(inverse permittivity) in a homogeneous tensor. Per-object lab-frame tensors and native '
                      'sampled inverses are recorded separately; scalar Lorentz volumes use high-frequency epsilon.')
    probe = config.get('field_probe_um')
    extra_arrays, extra_meta = {}, {}
    if probe:
        probe_point = mp.Vector3(*(probe[a] for a in 'xyz'))
        times, electric = [], []
        def sample(sim):
            times.append(float(sim.meep_time()/C_UM_PER_FS))
            values = [complex(sim.get_field_point(c,probe_point)) for c in (mp.Ex,mp.Ey,mp.Ez)]
            if any(abs(v.imag)>1e-10*max(1.,abs(v.real)) for v in values):
                raise ValueError('The real-current finite solver produced a complex-valued point field.')
            electric.append([v.real for v in values])
    sim = mp.Simulation(cell_size=mp.Vector3(*d), dimensions=3, resolution=resolution,
        **material_args, eps_averaging=False, boundary_layers=[mp.PML(config['pml_um'])],
        sources=[mp.Source(mp.CustomSource(current,start_time=0,center_frequency=1/wavelength),
                           component=mp.Ey,center=point)], Courant=.5)
    try:
        sim.init_sim()
        initialized = time.perf_counter()
        if probe:
            sim.run(mp.at_every(wavelength/16, sample),until=config['duration_fs']*C_UM_PER_FS)
            # Meep can invoke a final callback at the same step as the preceding sample.
            times, indices = np.unique(np.asarray(times),return_index=True)
            values = np.asarray(electric,dtype=np.float64)[indices]
            if len(times)<2 or not np.isfinite(values).all():
                raise RuntimeError('Insufficient finite samples at the selected physical probe.')
            extra_arrays.update(probe_times_fs=times,probe_electric=values)
            extra_meta['field_probe'] = {'position_um':probe, 'samples':len(times),
                'sampling':'Native Meep get_field_point at the requested physical point, approximately 16 samples per optical period.',
                'components':['Ex','Ey','Ez'],'field_units':'Arbitrary source units'}
        else:
            sim.run(until=config['duration_fs']*C_UM_PER_FS)
        if native_materials:
            extra_arrays['design_object_labels'] = labels.transpose(2,1,0)
            homogeneous = np.ones(labels.shape,dtype=bool)
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    for dz in (-1,0,1):
                        homogeneous &= labels==np.roll(labels,(dx,dy,dz),(0,1,2))
            bulk_points=[]
            tensors=[]
            for i,obj in enumerate(scene['objects'],1):
                material=materials.get(obj.get('material_id'),{})
                if material.get('model') not in ('lorentz','uniaxial'):
                    continue
                cells=np.argwhere(homogeneous & (labels==i))
                row = {'object_id':obj['id'],'material_id':material['id'],'homogeneous_cells':len(cells)}
                if material.get('model')=='uniaxial':
                    from ..geometry_draft import uniaxial_tensor
                    expected_tensor=np.asarray(uniaxial_tensor(material))
                    row.update(label=i,epsilon_relative_xyz=expected_tensor.tolist(),axis_frame='scene Cartesian',
                               n_ordinary=material['n_ordinary'],n_extraordinary=material['n_extraordinary'],
                               polar_deg=material['polar_deg'],azimuth_deg=material['azimuth_deg'])
                    if len(cells):
                        center=cells[len(cells)//2]
                        coords=[float(axis[j]) for axis,j in zip(axes,center)]
                        inv=np.asarray([[sim.fields.get_chi1inv(c,d,mp.vec(*coords)) for d in (mp.X,mp.Y,mp.Z)]
                                        for c in (mp.Ex,mp.Ey,mp.Ez)],dtype=complex)
                        if not np.isfinite(inv).all() or np.max(abs(inv.imag))>1e-10:
                            raise ValueError('The native reciprocal dielectric tensor is not finite and real.')
                        error=float(abs(inv-np.linalg.inv(expected_tensor)).max())
                        if error>1e-7:
                            raise ValueError(f'Native inverse dielectric tensor differs in {obj["name"]} by {error:.5g}.')
                        row.update(position_um=coords,native_inverse_epsilon_xyz=inv.real.tolist(),maximum_inverse_error=error)
                    tensors.append(row)
                    continue
                if len(cells):
                    index=cells[len(cells)//2]
                    coords=[float(axis[j]) for axis,j in zip(axes,index)]
                    measured=complex(sim.get_epsilon_point(mp.Vector3(*coords),frequency=1/wavelength))
                    nk=evaluate_material(material,wavelength)
                    expected_c=complex(nk['n'],nk['k'])**2
                    if not np.isfinite(measured):
                        raise ValueError('Nonfinite native frequency-dependent permittivity.')
                    row.update(position_um=coords,native_epsilon=[measured.real,measured.imag],
                               analytic_epsilon=[expected_c.real,expected_c.imag],complex_error=abs(measured-expected_c))
                bulk_points.append(row)
            if tensors:
                sampled=[row for row in tensors if 'native_inverse_epsilon_xyz' in row]
                extra_arrays['tensor_sample_labels']=np.array([r['label'] for r in sampled],dtype=np.int16)
                extra_arrays['tensor_sample_positions_um']=np.array([r['position_um'] for r in sampled],float).reshape(-1,3)
                extra_arrays['tensor_native_inverse_xyz']=np.array([r['native_inverse_epsilon_xyz'] for r in sampled],float).reshape(-1,3,3)
                extra_meta['dielectric_tensors']=tensors
            if causal:
                extra_meta['material_probes']=bulk_points
        vol = mp.Volume(center=mp.Vector3(),size=mp.Vector3(*d))
        fields = np.stack([np.asarray(sim.get_array(component=c,vol=vol),dtype=np.float32).transpose(2,1,0)
                           for c in (mp.Ex,mp.Ey,mp.Ez)])
        actual = np.asarray(sim.get_array(component=mp.Dielectric,vol=vol),dtype=np.float32).transpose(2,1,0)
        x,y,z,_=sim.get_array_metadata(vol=vol)
        expected = epsilon.transpose(2,1,0)
        if actual.shape != expected.shape:
            raise RuntimeError('Meep output coordinates do not cover the compiled physical grid.')
        for native, design in zip((x,y,z),axes):
            if np.max(abs(native-design)) > .51/resolution:
                raise RuntimeError('Meep native samples are displaced by more than half a grid cell.')
        bulk = np.ones(expected.shape, dtype=bool)
        for iz in (-1,0,1):
            for iy in (-1,0,1):
                for ix in (-1,0,1):
                    bulk &= expected == np.roll(expected,(iz,iy,ix),(0,1,2))
                    if tensor:
                        lab=extra_arrays['design_object_labels']
                        bulk &= lab==np.roll(lab,(iz,iy,ix),(0,1,2))
        bulk_error = float(np.max(abs(actual[bulk]-expected[bulk])))
        if bulk_error > 1e-5:
            raise RuntimeError(f'Meep dielectric differs inside homogeneous grid regions by {bulk_error}.')
        arrays=validate_volume({'fields':fields,'field':fields[1],'epsilon':actual,'x_um':x,'y_um':y,'z_um':z})
        # Preserve the requested physical raster separately from the sampled
        # dielectric at interpolated output locations (particularly interfaces).
        output = Path(output_dir)
        output.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(output/'arrays.npz',**arrays, **extra_arrays, design_epsilon=epsilon.transpose(2,1,0),
                            **{f'design_{a}_um':v for a,v in zip('xyz',axes)})
        actual_time,steps = float(sim.meep_time()/C_UM_PER_FS),int(sim.timestep())
    finally:
        sim.reset_meep()
    return {**extra_meta,'solver':'meep','device':'cpu','actual_device':'CPU','device_name':'CPU','dimensions':'3D',
        'versions':{'meep':mp.__version__,'numpy':np.__version__,'python':platform.python_version()},
        'field_component':'Ey','field_components':['Ex','Ey','Ez'],'field_shape':list(fields[1].shape),
        'grid_shape':counts,'field_units':'arbitrary point-current source units','array_order':'component,z,y,x',
        'precision':'Meep native evolution, float32 exported fields','actual_duration_fs':actual_time,'time_steps':steps,
        'field_sampling':'Native Meep final-time get_array electric fields on common output coordinates.',
        'material_sampling':sampling,
        'geometry_translation':spec,
        'material_grid_check':{'bulk_voxels':int(bulk.sum()),'maximum_bulk_error':bulk_error,
            'rule':'Compare only uniform 3x3x3 neighborhoods. Interface values include Meep interpolation.'},
        'source':{'type':'Ey point current, ramped sinusoid','requested_um':spec['requested_source_um'],
            'position_um':spec['source_um'],'wavelength_um':wavelength,'startup_periods':4},
        'boundaries':{'faces':'six PML','pml_um':config['pml_um']},
        'timings':{'initialization_s':initialized-started,'total_s':time.perf_counter()-started},
        'assumptions':['Finite as-drawn solids in homogeneous cladding. Fields include the near-source field.']}
