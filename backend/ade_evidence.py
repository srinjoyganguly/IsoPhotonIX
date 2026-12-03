"""Reconstruct finite-layout FDTDX material and clock evidence from the saved physical project."""
import math
import numpy as np

from .layout_grid import rasterize
from .solver_environment import native_target_matches

C = 299_792_458.


def validate_ade(data, metadata, config):
    """Check the recorded coefficients, material labels, sample clock and constitutive response."""
    if config.get('solver') != 'fdtdx':
        return
    spec, axes, epsilon, labels = rasterize(config, include_labels=True)
    if not spec.get('native_lorentz'):
        return
    solver = metadata.get('dispersive_update') or {}
    dt = .99 / (math.sqrt(3) * config['resolution'] * 1e6 * C)
    steps = metadata['time_steps']
    times, electric = data['probe_times_fs'], data['probe_electric']
    performance = metadata.get('performance') or {}
    if (not native_target_matches(config,metadata) or performance.get('platform') != config['device']
            or performance.get('device') != metadata['actual_device']
            or performance.get('device_kind') != metadata.get('device_name')
            or (config['device']=='gpu' and 'nvidia' not in str(metadata.get('device_name','')).lower())
            or metadata['device'] != config['device'] or metadata['solver'] != 'fdtdx'
            or metadata['field_probe']['position_um'] != config['field_probe_um']
            or metadata['source']['position_um'] != spec['source_um']
            or metadata['source']['requested_um'] != config['source_um']
            or type(steps) is not int or abs(steps * dt * 1e15 - config['duration_fs']) > dt * 1e15
            or not np.isclose(solver['time_step_seconds'], dt, rtol=1e-12, atol=0)
            or times.shape != (steps+1,) or electric.shape != (steps+1,3)
            or not np.allclose(times, np.arange(steps+1)*dt*1e15, rtol=1e-12, atol=1e-12)
            or not np.isclose(metadata['actual_duration_fs'], times[-1], rtol=1e-12, atol=1e-12)
            or not np.all(electric[0] == 0) or not np.isfinite(electric).all() or not np.any(electric[:,1])):
        raise ValueError('Native FDTDX probe, time step, source or explicit target differs from the physical project.')
    geom = metadata['geometry_translation']
    if (not np.array_equal(data['design_object_labels'].T, labels)
            or not np.array_equal(data['design_epsilon'].T, epsilon)
            or not all(np.array_equal(data[f'design_{a}_um'], v) for a,v in zip('xyz', axes))
            or any(geom.get(k) != spec[k] for k in ('grid','label_xyz_sha256','epsilon_xyz_sha256','objects'))
            or solver['labels_present'] != np.unique(labels).tolist()):
        raise ValueError('Saved FDTDX material occupancy differs from the physical project.')
    raw_epsilon = data['raw_epsilon']
    placement = metadata['material_grid_check']
    if (raw_epsilon.shape != epsilon.T.shape or not np.isfinite(raw_epsilon).all()
            or placement['cells'] != epsilon.size):
        raise ValueError('Invalid native high-frequency dielectric grid.')
    placement_error = float(np.max(abs(raw_epsilon-epsilon.T)))
    if (placement_error > 1e-5 or not math.isclose(placement_error, placement['maximum_absolute_error'],
                                                   rel_tol=0., abs_tol=2e-12)):
        raise ValueError('Native high-frequency permittivity exceeds its measured placement bound.')
    raw_fields = data['raw_fields']
    if raw_fields.shape != (3,*epsilon.T.shape) or not np.isfinite(raw_fields).all():
        raise ValueError('Invalid finite native staggered electric volume.')
    pitch = 1/config['resolution']
    lower_axes = [np.asarray(centers)-pitch/2 for centers in axes]
    if not all(np.array_equal(data[f'raw_{a}_um'],v) for a,v in zip('xyz',lower_axes)):
        raise ValueError('Native staggered field axes disagree with the physical project.')
    point = np.array([config['field_probe_um'][a] for a in 'xyz'])
    eps32 = np.finfo(np.float32).eps
    for component in range(3):
        cell_indices = []
        fractions = []
        for dimension,base in enumerate(lower_axes):
            axis = base + (pitch/2 if dimension == component else 0.)
            lo = int(np.clip(np.searchsorted(axis,point[dimension],side='right')-1,0,len(axis)-2))
            fraction = (point[dimension]-axis[lo])/(axis[lo+1]-axis[lo])
            if not -1e-10 <= fraction <= 1+1e-10:
                raise ValueError('The native final-field probe lies outside its reconstruction stencil.')
            cell_indices.append(lo)
            fractions.append(fraction)
        x,y,z = cell_indices
        weights = [np.array([1.-f,f]) for f in reversed(fractions)]
        stencil = raw_fields[component,z:z+2,y:y+2,x:x+2].astype(float)
        value = np.einsum('zyx,z,y,x->',stencil,*weights)
        scale = np.einsum('zyx,z,y,x->',abs(stencil),*weights)
        if abs(value-electric[-1,component]) > 16*eps32*scale+1e-30:
            raise ValueError('Native final staggered field disagrees with the physical electric probe.')
    materials = {m['id']:m for m in config['geometry']['materials']}
    objects = config['geometry']['objects']
    bound = [(j,obj,materials[obj['material_id']]) for j,obj in enumerate(objects,1)
             if materials.get(obj.get('material_id'),{}).get('model') == 'lorentz']
    count = max(len(m['poles']) for _,_,m in bound)
    measured = data['ade_c1_c2_c3_by_label']
    if measured.shape != (len(objects)+1,count,3) or solver['pole_count'] != count:
        raise ValueError('Saved auxiliary polarization table has the wrong dimensions.')
    expected = np.zeros(measured.shape, dtype=float)
    records = metadata['material_probes']
    if len(records) != len(bound):
        raise ValueError('Missing finite-layout material response records.')
    f = 1/config['wavelength_um']
    phase = np.exp(-2j*np.pi*C*1e6*dt*f)
    for (j,obj,material),row in zip(bound,records,strict=True):
        occupied = geom['objects'][j-1]['assigned_cells']
        if (row['label'],row['object_id'],row['material_id'],row['assigned_cells']) != (j,obj['id'],material['id'],occupied):
            raise ValueError('The saved Lorentz material is bound to a different solid.')
        if not occupied:
            if any(k in row for k in ('native_epsilon','analytic_epsilon','position_um','complex_error')):
                raise ValueError('Unoccupied material cannot furnish a native sample.')
            continue
        analytic = complex(material['epsilon_inf'])
        discrete = complex(material['epsilon_inf'])
        for i,p in enumerate(material['poles']):
            resonance, damping, strength = p['resonance_per_um'],p['gamma_per_um'],p['delta_epsilon']
            u = 2*np.pi*C*1e6*dt*resonance
            v = 2*np.pi*C*1e6*dt*damping/2
            expected[j,i,:] = [(2-u*u)/(1+v), (v-1)/(1+v), strength*u*u/(1+v)]
            analytic += strength*resonance**2/(resonance**2-f**2-1j*damping*f)
            a,b,g = measured[j,i].astype(float)
            discrete += g/(phase-a-b/phase)
        pos = np.asarray(row['position_um'])
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError('Invalid material sampling position.')
        cell = tuple(int(np.argmin(abs(values-x))) for values,x in zip(axes,pos))
        if (labels[cell] != j or any(abs(values[k]-x)>1e-12 for values,k,x in zip(axes,cell,pos))
                or not np.allclose(row['analytic_epsilon'], [analytic.real,analytic.imag], rtol=0, atol=2e-10)
                or not np.allclose(row['native_epsilon'], [discrete.real,discrete.imag], rtol=1e-10, atol=2e-10)
                or not np.isclose(row['complex_error'], abs(discrete-analytic), rtol=1e-10,atol=2e-10)):
            raise ValueError('Saved sample and constitutive response disagree with the measured coefficients and physical project.')
    if not np.allclose(measured,expected,rtol=0,atol=3e-6):
        raise ValueError('Native auxiliary coefficients disagree with the registered oscillator equation.')
    maximum = float(abs(measured-expected).max())
    stated = solver['maximum_absolute_coefficient_error']
    if not (np.isfinite(stated) and maximum-2e-12 <= stated <= 3e-6):
        raise ValueError('Reported native coefficient discrepancy is inconsistent with the saved evidence.')
    current = metadata['source'].get('current_check')
    kind = metadata['source']['type']
    if kind == 'Ey fixed impressed electric point current, native ramped sinusoid' or current is not None:
        if not isinstance(current,dict) or 'fixed impressed' not in kind:
            raise ValueError('Missing or inconsistent fixed impressed-current source evidence.')
        cell = tuple(spec['source_grid_index'])
        background = float(raw_epsilon[cell[::-1]])
        index = current['test_step']
        if type(index) is not int or not 0 <= index < steps or current['source_label'] != int(labels[cell]):
            raise ValueError('The source-current measurement references the wrong cell or sample.')
        period = config['wavelength_um']*1e-6/C
        time = index*dt
        ramp = -np.cos(2*np.pi*time/period)*min(time/(4*period),1.)
        candidates = np.arange(max(2,min(steps,round(5*period/dt)+2)))
        reference_peak = float(np.max(abs(np.cos(2*np.pi*candidates*dt/period)
                                           *np.clip(candidates*dt/(4*period),0.,1.))))
        if reference_peak <= 0 or abs(ramp) < reference_peak*(1-2e-10):
            raise ValueError('The saved native source-current check requires a nonzero near-peak injected sample.')
        expected_kick = -(.99/math.sqrt(3))*ramp/background
        if (not np.isclose(current['epsilon_inf'],background,rtol=0.,atol=2e-12)
                or not np.isclose(current['profile_sample'],ramp,rtol=1e-12,atol=1e-12)
                or not np.isclose(current['expected_zero_field_delta_Ey'],expected_kick,rtol=2e-7,atol=1e-12)
                or not np.isclose(current['actual_zero_field_delta_Ey'],expected_kick,rtol=2e-6,atol=1e-12)):
            raise ValueError('The saved native current impulse disagrees with the physical project.')
        source_convention='verified fixed impressed current'
    elif kind == 'Ey soft electric point dipole, native ramped sinusoid':
        source_convention='native source with material-dependent amplitude'
    else:
        raise ValueError('Unrecognized finite dispersive source convention.')
    return {'source_convention':source_convention,'validated_materials':len(records),'saved_occupied_labels':solver['labels_present'],
            'coefficient_error':maximum,'time_step_seconds':dt,'steps':steps}
