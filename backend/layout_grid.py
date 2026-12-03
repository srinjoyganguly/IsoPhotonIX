"""Rasterize a finite editor scene on a documented cell-centre grid, in µm."""
import hashlib
import math

import numpy as np

from .geometry_draft import geometry_bounds, validate_geometry, evaluate_material
from .voxel_material import cuboid_ranges

AXES = 'xyz'
MAX_CELLS = 1_200_000


def layout_spec(config):
    scene = validate_geometry(config['geometry'])
    objects = scene['objects']
    if scene['mode'] != 'draft-3d' or not 1 <= len(objects) <= 128:
        raise ValueError('The finite-layout study requires 1–128 physical solids in a 3D draft.')
    resolution, pml = config['resolution'], config['pml_um']
    materials = {m['id']: m for m in scene.get('materials', [])}
    bounds = [geometry_bounds(obj) for obj in objects]
    uses_lorentz = False
    uses_tensor = False
    largest_index = config['cladding_index']
    for obj in objects:
        model = materials.get(obj.get('material_id'))
        if model and model['model']=='uniaxial':
            if (config['solver'],config['device'])!=('meep','cpu'):
                raise ValueError('Rotated finite dielectric tensors require explicit Meep CPU execution.')
            if not config.get('field_probe_um') or config.get('interface_sampling','cell-center')!='cell-center':
                raise ValueError('Select a physical electric probe and cell-center sampling for anisotropic material.')
            largest_index=max(largest_index,model['n_ordinary'],model['n_extraordinary'])
            uses_tensor=True
        elif model and model['model'] == 'lorentz':
            if (config['solver'],config['device']) not in (('meep','cpu'),('fdtdx','cpu'),('fdtdx','gpu')):
                raise ValueError('Choose Meep CPU or an explicit FDTDX CPU/NVIDIA target for passive Lorentz solids.')
            if not config.get('field_probe_um'):
                raise ValueError('For a causal solid, select an explicit field probe in the finite layout.')
            if config.get('interface_sampling','cell-center') not in ('cell-center','yee-half-open'):
                raise ValueError('Causal solids require a labelled cell-center or half-open Yee material grid.')
            nk = evaluate_material(model, config['wavelength_um'])
            largest_index = max(largest_index, nk['n'], nk['k'], math.sqrt(model['epsilon_inf']))
            courant=.5 if config['solver']=='meep' else .99/math.sqrt(3)
            if any(max(p['resonance_per_um'],p['gamma_per_um'])*courant/resolution > .1 for p in model['poles']):
                raise ValueError('Refine the time step to resolve every Lorentz pole.')
            uses_lorentz = True
        else:
            if model and (model['model'] != 'constant-nk' or model['k'] != 0):
                raise ValueError(f"{obj['name']} needs a constant, lossless or validated passive Lorentz material.")
            if not 1 <= obj['refractive_index'] <= 5:
                raise ValueError('Layout core indices must be in [1,5].')
            largest_index = max(largest_index, obj['refractive_index'])
        if obj['size']['z'] * resolution < 2:
            raise ValueError(f"{obj['name']} is thinner than two grid cells. Increase thickness or resolution.")
    if config.get('interface_sampling')=='yee-half-open' and not uses_lorentz:
        raise ValueError('Half-open Yee sampling requires passive Lorentz solids.')
    if config['wavelength_um'] * resolution / largest_index < 10 or pml * resolution < 8:
        raise ValueError('Use at least ten cells per material wavelength and eight per PML.')
    grid = []
    for axis in AXES:
        outer = max(max(abs(b['min'][axis]), abs(b['max'][axis])) for b in bounds)
        size = max(scene['domain'][axis], 2 * (outer + pml + .4))
        grid.append(math.ceil(size * resolution - 1e-10))
    cells = math.prod(grid)
    if cells > MAX_CELLS:
        raise ValueError(f'This layout requires {cells:,} cells. The local limit is {MAX_CELLS:,}; reduce the domain or physical dimensions.')
    domain = {axis: count/resolution for axis,count in zip(AXES,grid)}
    source = config['source_um']
    # Snap to the nearest Ey Yee location: (i,j+1/2,k) in cell coordinates.
    offsets = (0., .5, 0.)
    index = [math.floor(source[a]*resolution + n/2 - offset + .5) for a,n,offset in zip(AXES,grid,offsets)]
    actual = {a: (i+off-n/2)/resolution for a,i,n,off in zip(AXES,index,grid,offsets)}
    for a in AXES:
        if max(abs(source[a]), abs(actual[a])) + pml + 1/resolution >= domain[a]/2:
            raise ValueError('Place the dipole at least one grid cell inside all absorbing layers.')
    probe = config.get('field_probe_um')
    if probe:
        if config['solver']=='fdtdx' and not uses_lorentz:
            raise ValueError('The FDTDX point-probe route requires a finite passive Lorentz material.')
        if any(abs(probe[a])+pml+1/resolution >= domain[a]/2 for a in AXES):
            raise ValueError('Place the field probe at least one grid cell inside all absorbing layers.')
    courant = .5 if config['solver']=='meep' else .99 / math.sqrt(3)
    steps = math.ceil(config['duration_fs']*.299792458*resolution/courant)
    if steps*cells > 1_200_000_000:
        raise ValueError('The layout grid × time steps exceeds 1.2 billion cell updates.')
    spec = {'domain':domain, 'grid':grid, 'cells':cells, 'estimated_steps':steps,
            'cell_updates':steps*cells, 'source_grid_index':index, 'source_um':actual,
            'requested_source_um':dict(source), 'pml_um':pml, 'grid_spacing_um':1/resolution,
            'planning_memory_mib':round(cells*1024/2**20),
            'note':'Planning estimate. The finite structure ends inside cladding on every side.'}
    if uses_tensor:
        spec['native_uniaxial']=True
    if uses_lorentz:
        spec['native_lorentz'] = True
        if config['solver']=='fdtdx':
            poles=max(len(materials[obj['material_id']]['poles']) for obj in objects
                      if materials.get(obj.get('material_id'),{}).get('model')=='lorentz')
            spec['auxiliary_poles_per_cell']=poles
            spec['planning_memory_mib']+=math.ceil(cells*72*poles/2**20)
    if probe:
        spec['field_probe_um'] = dict(probe)
    return spec


def yee_permittivity(epsilon):
    """Interpolate a cell-centred scalar raster to the staggered electric sites.

    For example, Ey at (i, j+1/2, k) averages the four adjacent centres
    in x and z. Exterior cladding extends to the domain edge without wrapping.
    This is an arithmetic interpolation of the voxel model, not an exact
    treatment of the electromagnetic jump conditions of a curved interface.
    """
    def to_face(values, axis):
        previous = np.maximum(np.arange(values.shape[axis]) - 1, 0)
        return (values + np.take(values, previous, axis=axis)) * .5

    return np.stack([to_face(to_face(epsilon, y), z) for y, z in ((1, 2), (0, 2), (0, 1))])


def _inside(contour, x, y):
    """Even–odd inclusion with an explicit boundary rule on sampled centres."""
    inside = np.zeros(x.shape, dtype=bool)
    boundary = np.zeros_like(inside)
    for a,b in zip(contour, contour[1:]+contour[:1]):
        dx,dy = b['x']-a['x'],b['y']-a['y']
        u,v = x-a['x'],y-a['y']
        tol = 1e-11
        boundary |= ((abs(dx*v-dy*u) <= tol*math.hypot(dx,dy)) &
                     (u*dx+v*dy >= -tol) & (u*dx+v*dy <= dx*dx+dy*dy+tol))
        if dy:
            inside ^= ((a['y']>y)!=(b['y']>y)) & (x < a['x']+(y-a['y'])*dx/dy)
    return inside | boundary


def _footprint(obj, x, y):
    a = math.radians(obj['rotation_deg'])
    x,y = x-obj['position']['x'], y-obj['position']['y']
    u,v = math.cos(a)*x+math.sin(a)*y, -math.sin(a)*x+math.cos(a)*y
    if obj['kind']=='box':
        return (abs(u)<=obj['size']['x']/2+1e-12) & (abs(v)<=obj['size']['y']/2+1e-12)
    if obj['kind'] in ('ring','cylinder'):
        radius = np.hypot(u,v)
        mask = radius <= obj['radius']+1e-12
        if obj['kind']=='ring':
            hole = radius < obj['inner_radius']
            if not np.any(hole):
                raise ValueError(f"{obj['name']} has an unresolved inner opening.")
            mask &= ~hole
        return mask
    mask = _inside(obj['vertices'],u,v)
    for hole in obj['holes']:
        cut = _inside(hole,u,v)
        if not np.any(cut):
            raise ValueError(f"{obj['name']} has a hole with zero sampled cells. Refine the grid.")
        mask &= ~cut
    return mask


def rasterize(config, *, include_labels=False):
    """Return physical permittivity in [x,y,z]. Last solid wins on overlap."""
    spec = layout_spec(config)
    axes = [(np.arange(n)+.5-n/2)/config['resolution'] for n in spec['grid']]
    epsilon = np.full(spec['grid'],config['cladding_index']**2,dtype=np.float32)
    labels = np.zeros(epsilon.shape,dtype=np.uint8) if include_labels or spec.get('native_lorentz') or spec.get('native_uniaxial') else None
    materials = {m['id']:m for m in config['geometry'].get('materials',[])}
    records = []
    for label,obj in enumerate(config['geometry']['objects'],1):
        bounds = geometry_bounds(obj)
        sections = [slice(np.searchsorted(axis,bounds['min'][a]-1e-12),
                          np.searchsorted(axis,bounds['max'][a]+1e-12,side='right')) for a,axis in zip(AXES,axes)]
        x,y = np.meshgrid(axes[0][sections[0]],axes[1][sections[1]],indexing='ij')
        footprint = _footprint(obj,x,y)
        slab = epsilon[tuple(sections)]
        count = int(np.count_nonzero(footprint)*slab.shape[2])
        if count == 0:
            raise ValueError(f"{obj['name']} covers zero cell centres. Refine the grid or enlarge the feature.")
        material = materials.get(obj.get('material_id'),{})
        if material.get('model')=='uniaxial':
            # Meep Dielectric exports the harmonic average of principal permittivities.
            scalar_view=3/(2/material['n_ordinary']**2+1/material['n_extraordinary']**2)
        else:
            scalar_view=material['epsilon_inf'] if material.get('model')=='lorentz' else obj['refractive_index']**2
        slab[footprint,:]=scalar_view
        if labels is not None:
            labels[tuple(sections)][footprint,:] = label
        records.append({'id':obj['id'], 'sampled_cells_before_overlaps':count})
    spec.update(objects=records, epsilon_xyz_sha256=hashlib.sha256(epsilon.astype('<f4',copy=False).tobytes()).hexdigest(),
                precedence='Last solid in editor object order wins. A polygon hole removes only that polygon. Visibility is display-only.')
    if labels is not None:
        counts = np.bincount(labels.ravel(),minlength=1+len(records))
        for i,(record,obj) in enumerate(zip(records,config['geometry']['objects']),1):
            record.update(label=i,material_id=obj.get('material_id'),assigned_cells=int(counts[i]))
        if (spec.get('native_lorentz') and config['solver']=='fdtdx' and not any(
                counts[i] and materials.get(obj.get('material_id'),{}).get('model')=='lorentz'
                for i,obj in enumerate(config['geometry']['objects'],1))):
            raise ValueError('The occupied material grid has no passive Lorentz cells. Later solids cover all dispersive solids.')
        if spec.get('native_lorentz') or spec.get('native_uniaxial'):
            spec['native_cuboids'] = len(cuboid_ranges(labels))
            spec['label_xyz_sha256'] = hashlib.sha256(labels.tobytes(order='C')).hexdigest()
        if include_labels:
            return spec, axes, epsilon, labels
    return spec, axes, epsilon
