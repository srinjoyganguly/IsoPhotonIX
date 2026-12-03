"""Compile coupled physical parameter changes into bounded, reproducible Cartesian studies."""
from itertools import product
import hashlib
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .component_library import get_catalog, INTEGER_PARAMETERS
from .library_layout import apply_recipe_parameter, connection_status
from .ports3d import ModalPortStudy
from .project import canonical_bytes, normalize_project

GEOMETRY_UNITS = {f'{group}.{axis}': 'µm' for group in ('size', 'position') for axis in 'xyz'}
GEOMETRY_UNITS.update(rotation_deg='degrees', refractive_index='1', radius='µm', inner_radius='µm')
RECIPE_UNITS = {'component.'+p['key']: p['unit'] or '1'
                for c in get_catalog()['components'] for p in c['parameters']}
OBJECT_UNITS = {**GEOMETRY_UNITS, **RECIPE_UNITS}
STUDY_UNITS = {'incidence_deg': 'degrees', 'half_orders': 'orders', 'resolution': 'cells/µm',
               'duration_fs': 'fs', 'wavelength_um': 'µm', 'pml_um': 'µm',
               'top_index': '1', 'bottom_index': '1', 'frequency_points': 'samples','cladding_index':'1'}
INTEGRAL = {'resolution', 'half_orders', 'frequency_points'}


def digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


class Axis(BaseModel):
    model_config = ConfigDict(extra='forbid')
    parameter: str
    objects: list[str] = Field(default_factory=list, max_length=64)
    values: list[float] = Field(min_length=2, max_length=8)

    @field_validator('values', mode='before')
    @classmethod
    def finite_coordinates(cls, value):
        if not isinstance(value, list) or any(type(v) not in (float, int) or not math.isfinite(v) for v in value):
            raise ValueError('Use a list of finite numerical coordinates.')
        if len(set(value)) != len(value):
            raise ValueError('Every coordinate on an axis must be distinct.')
        return value

    @model_validator(mode='after')
    def physical(self):
        units = OBJECT_UNITS if self.objects else STUDY_UNITS
        if self.parameter not in units or len(set(self.objects)) != len(self.objects):
            raise ValueError('Choose an editable physical parameter and distinct object IDs.')
        if self.is_integral() and not all(v.is_integer() for v in self.values):
            raise ValueError('This study parameter requires integer coordinates.')
        return self

    def is_integral(self):
        return (not self.objects and self.parameter in INTEGRAL) or (
            self.parameter.startswith('component.') and self.parameter.split('.',1)[1] in INTEGER_PARAMETERS)

    def description(self):
        return {**self.model_dump(), 'unit': (OBJECT_UNITS if self.objects else STUDY_UNITS)[self.parameter]}

    def assign(self, scene, settings, value):
        if not self.objects:
            current = settings.get(self.parameter)
            if type(current) not in (int, float):
                raise ValueError(f'{self.parameter} is not a scalar parameter of this study.')
            settings[self.parameter] = int(value) if self.parameter in INTEGRAL else value
            return
        if self.parameter in RECIPE_UNITS:
            for component in self.objects:
                apply_recipe_parameter(scene, component, self.parameter.split('.',1)[1], value)
            return
        solids = {solid['id']: solid for solid in scene['objects']}
        for key in self.objects:
            if key not in solids:
                raise ValueError(f'Unknown geometry object {key}.')
            target = solids[key]
            shape = target['kind']
            if ((self.parameter in ('size.x','size.y') and shape != 'box')
                    or (self.parameter == 'radius' and shape not in ('ring','cylinder'))
                    or (self.parameter == 'inner_radius' and shape != 'ring')
                    or (self.parameter == 'rotation_deg' and shape in ('ring','cylinder'))):
                raise ValueError(f'{self.parameter} does not alter the physical {shape} geometry.')
            if target.get('component_id'):
                raise ValueError('This solid belongs to a parametric component. Change its recipe to preserve its ports and geometry.')
            if self.parameter == 'refractive_index' and target.get('material_id'):
                raise ValueError('Edit the assigned material or choose a solid with an explicit refractive index.')
            parts = self.parameter.split('.')
            if len(parts) == 2:
                target = target.get(parts[0], {})
            if type(target.get(parts[-1])) not in (int, float):
                raise ValueError(f'{key} does not expose {self.parameter} as an editable physical parameter.')
            target[parts[-1]] = value


class UniformTrials(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    kind: Literal['independent-uniform'] = 'independent-uniform'
    seed: int = Field(ge=0, le=2**32-1)
    count: int = Field(ge=4, le=32)


class StripMeshLimits(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    relative_neff: float = Field(.005, gt=0., le=.1)
    relative_area: float = Field(.01, gt=0., le=.2)


class SweepRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    project: dict
    axes: list[Axis] = Field(min_length=1, max_length=2)
    sampling: UniformTrials | None = None
    strip_mesh_limits: StripMeshLimits | None = None


def sweep_plan(document, study_id):
    request = SweepRequest.model_validate(document)
    project = normalize_project(request.project)
    original = project.compile(study_id)
    axes = request.axes
    affected = [(obj, a.parameter) for a in axes for obj in (a.objects or [None])]
    if len(set(affected)) != len(affected):
        raise ValueError('Use disjoint physical parameters on the two axes.')
    sampling = request.sampling
    is_strip=original.study_type=='strip-vector-modes'
    pure_strip_mesh=is_strip and sampling is None and len(axes)==1 and axes[0].parameter=='resolution' and not axes[0].objects
    if request.strip_mesh_limits is not None and not pure_strip_mesh:
        raise ValueError('Strip mesh limits apply only to a Cartesian resolution-only strip scan.')
    if is_strip:
        for axis in axes:
            if not axis.objects:
                allowed=axis.parameter in ('resolution','wavelength_um','cladding_index')
            elif axis.parameter.startswith('component.'):
                allowed=True
            else:
                allowed=axis.objects==[original.core_object_id] and axis.parameter in ('size.y','size.z','refractive_index')
            if not allowed:
                raise ValueError('Change the strip core width, height or index, cladding index, wavelength or mesh.')

    if sampling is None:
        if math.prod(len(a.values) for a in axes) > 16:
            raise ValueError('Use at most sixteen Cartesian cases.')
        points = product(*(a.values for a in axes))
    else:
        import numpy as np
        if any(len(a.values) != 2 or a.values[0] >= a.values[1] or
               a.is_integral() for a in axes):
            raise ValueError('A continuous uniform tolerance needs increasing lower and upper bounds on each axis.')
        rng = np.random.Generator(np.random.PCG64(sampling.seed))
        points = rng.uniform([a.values[0] for a in axes], [a.values[1] for a in axes],
                             size=(sampling.count,len(axes))).tolist()
    aligned = set()
    if project.geometry.get('connections') and any(a.parameter in RECIPE_UNITS for a in axes):
        aligned = {row['id'] for row in connection_status(project.geometry) if row['state'] == 'aligned'}
    cases, seen = [], set()
    physical_sections=set()
    for coordinates in points:
        data = project.model_dump()
        selected = next(s for s in data['studies'] if s['id'] == study_id)
        try:
            for axis, coordinate in zip(axes, coordinates):
                axis.assign(data['geometry'], selected['settings'], coordinate)
            if aligned and any(edge['id'] in aligned and edge['state'] != 'aligned'
                               for edge in connection_status(data['geometry'])):
                raise ValueError('This change breaks a previously aligned port connection. Sweep connected components together or revise the route.')
            variant = normalize_project(data)
            compiled = variant.compile(study_id)
            estimate = compiled.estimate() if isinstance(compiled, ModalPortStudy) else compiled.layout()
            if is_strip:
                signature=tuple(estimate[k] for k in ('width_um','height_um','core_index','cladding_index','span_y_um','span_z_um','wavelength_um','resolution','family'))
                if signature in physical_sections:
                    raise ValueError('These edits produce an identical physical strip cross-section and selected study.')
                physical_sections.add(signature)
            identity = digest(compiled.model_dump())
            if identity in seen:
                raise ValueError('These edits generate an identical solver configuration. Choose a parameter that affects this study.')
            seen.add(identity)
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f'Invalid sweep coordinates {list(coordinates)}: {error}') from error
        case = variant.model_dump()
        cases.append({'index': len(cases), 'coordinates': list(coordinates), 'config_sha256': identity,
                      'project_sha256': digest(case), 'estimate': estimate, 'project': case})
    description = [a.description() for a in axes]
    content = [study_id, description, [c['project_sha256'] for c in cases], [c['config_sha256'] for c in cases]]
    sampling_description = {'kind':'cartesian'} if sampling is None else {**sampling.model_dump(),'generator':'NumPy PCG64'}
    if pure_strip_mesh:
        sampling_description['strip_mesh_limits']=(request.strip_mesh_limits or StripMeshLimits()).model_dump()
    if sampling_description != {'kind':'cartesian'}:
        content.append(sampling_description)
    identity = digest(content)
    return {'schema': 'isophotonix-parameter-sweep-v1', 'study_id': study_id, 'solver': original.solver,
            'device': original.device, 'plan_sha256': identity, 'axes': description, 'sampling': sampling_description, 'cases': cases}


def preview(plan):
    return {**plan, 'cases': [{key: value for key, value in c.items() if key != 'project'} for c in plan['cases']]}
