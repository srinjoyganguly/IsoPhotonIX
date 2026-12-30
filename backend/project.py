"""Portable projects. Editable scene objects bind to native studies at execution."""
import copy
import hashlib
import math
import json
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, StringConstraints, field_validator, model_validator

from .causal_film import FilmSettings, FilmStudy
from .dbr_study import DbrSettings,DbrStudy
from .electrostatic_project import ElectrostaticSettings, ElectrostaticStudy
from .eme_project import EmeSettings,EmeStudy
from .vector_eme_project import VectorEmeSettings,VectorEmeStudy
from .vector_cell_project import VectorCellSettings,VectorCellStudy
from .beamz_planar import BeamzPlanarSettings,BeamzPlanarStudy
from .scalar_wave import ScalarWaveSettings,ScalarWaveStudy
from .slab_modes import SlabModeSettings,SlabModeStudy
from .strip_modes import StripModeSettings,StripModeStudy
from .geometry_draft import SOLID_KEYS, validate_geometry
from .layout_study import LayoutSettings, LayoutStudy
from .periodic_project import PeriodicSettings, compile_periodic, project_from_config
from .fdfd_project import FdfdProjectSettings, compile_fdfd, fdfd_project_from_config
from .process_stack import validate_process, validate_hierarchy
from .ports3d import ModalPortSettings, ModalPortStudy
from .study3d import StrictModel, Waveguide3DConfig
from .guide_experiment import GuideExperiment, GuidePoint, GuideSheetSource

MAX_PROJECT_BYTES = 4 * 1024 * 1024
ID = Annotated[str, StringConstraints(pattern=r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120, pattern=r'^[^\x00-\x1f\x7f]+$')]


ObjectId = Annotated[str, StringConstraints(pattern=r'^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')]


class ProjectPortSettings(ModalPortSettings):
    solver: Literal['meep', 'fdtdx']
    device: Literal['cpu', 'gpu']
    core_object_ids: list[ObjectId] = Field(min_length=1, max_length=3)
    substrate_object_id: ObjectId | None = None

    @model_validator(mode='after')
    def distinct_bindings(self):
        if self.solver == 'meep' and self.device == 'gpu':
            raise ValueError('Meep requires CPU; select FDTDX for the NVIDIA modal route.')
        ids = list(self.core_object_ids)
        if self.substrate_object_id is not None:
            ids.append(self.substrate_object_id)
        if len(ids) != len(set(ids)):
            raise ValueError('Modal core and substrate bindings must use distinct object IDs.')
        return self


class ProjectWaveguideSettings(StrictModel):
    """Native finite guide with its historical sheet excitation and six PML faces."""
    schema_version: Literal[2] = 2
    study_type: Literal['waveguide-3d'] = 'waveguide-3d'
    solver: Literal['meep', 'fdtdx']
    device: Literal['cpu', 'gpu']
    wavelength_um: float = copy.deepcopy(Waveguide3DConfig.model_fields['wavelength_um'])
    cladding_index: float = copy.deepcopy(Waveguide3DConfig.model_fields['cladding_index'])
    resolution: int = copy.deepcopy(Waveguide3DConfig.model_fields['resolution'])
    duration_fs: float = copy.deepcopy(Waveguide3DConfig.model_fields['duration_fs'])
    pml_um: float = copy.deepcopy(Waveguide3DConfig.model_fields['pml_um'])
    experiment: GuideExperiment | None = Field(default=None,exclude_if=lambda value:value is None)
    sheet_modal_x_um: list[float] = Field(default_factory=list,max_length=4,exclude_if=lambda value:not value)
    sheet_mode_count: Literal[1,2] = Field(default=1,exclude_if=lambda value:value==1)
    sheet_window_cycles: int | None = Field(default=None,ge=2,le=24,exclude_if=lambda value:value is None)
    sheet_source: GuideSheetSource | None = Field(default=None,exclude_if=lambda value:value is None)
    sheet_probes_um: list[GuidePoint] = Field(default_factory=list,max_length=4,exclude_if=lambda value:not value)

    @model_validator(mode='after')
    def native_target(self):
        from .solver_environment import dense_settings, meep_volume_supported
        dense_settings(self.model_dump())
        if self.solver == 'meep' and self.device == 'gpu' and not meep_volume_supported(self.model_dump()):
            raise ValueError('Use the default Ey sheet without probes for Meep CUDA.')
        return self


def _native_waveguide(scene, settings):
    """Preserve every solid, native material and reference geometry from the imported study."""
    if scene['schema_version'] == 1:
        return Waveguide3DConfig(geometry=scene, **settings.model_dump())
    if scene.get('connections'):
        raise ValueError('The native finite-waveguide study accepts only its core and optional substrate.')
    materials = {material['id']: material for material in scene['materials']}
    objects = []
    for obj in scene['objects']:
        if obj['kind'] != 'box':
            raise ValueError('The native finite-waveguide study requires axis-aligned boxes.')
        solid = {key: obj[key] for key in SOLID_KEYS}
        material = materials.get(obj.get('material_id'))
        if material is not None:
            if material['model'] != 'constant-nk' or material['k'] != 0:
                raise ValueError('The native finite-waveguide study requires constant lossless scalar materials.')
            solid['refractive_index'] = material['n']
        objects.append(solid)
    geometry = {key: scene[key] for key in ('schema', 'units', 'name', 'mode', 'domain')}
    geometry.update(schema_version=1, objects=objects)
    return Waveguide3DConfig(geometry=geometry, **settings.model_dump())


class ProjectStudy(StrictModel):
    id: ID
    name: Name
    settings: Annotated[LayoutSettings | ProjectWaveguideSettings | ProjectPortSettings | FilmSettings | DbrSettings | PeriodicSettings | FdfdProjectSettings | SlabModeSettings | StripModeSettings | ElectrostaticSettings | EmeSettings | VectorEmeSettings | VectorCellSettings | BeamzPlanarSettings | ScalarWaveSettings, Field(discriminator='study_type')]

    @field_validator('settings', mode='before')
    @classmethod
    def legacy_field_settings(cls, value):
        # Version 1 allowed field settings to omit the native study discriminator.
        if isinstance(value, dict) and 'study_type' not in value:
            return {'study_type': 'layout-3d', **value}
        return value


def _same(a, b):
    # Matches the established native waveguide validator's length tolerance in µm.
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-8)


def _join_core(segments, span):
    """Recover the interruptions from ordered physical rails with matched cross sections."""
    left, right = segments[0], segments[-1]
    for solid in segments:
        if not all(_same(solid['position'][a], 0) for a in ('y', 'z')):
            raise ValueError('Gap segments must be centred in y and z.')
        if (solid['refractive_index'] != left['refractive_index'] or
                any(not _same(solid['size'][a], left['size'][a]) for a in ('y', 'z'))):
            raise ValueError('Gap segments must have equal width, height and optical index.')
    edges = [(s['position']['x']-s['size']['x']/2, s['position']['x']+s['size']['x']/2) for s in segments]
    if not (_same(edges[0][0], -span/2) and _same(edges[-1][1], span/2)):
        raise ValueError('Bind left then right core segments; their outer faces must reach both x boundaries.')
    gaps = [(prev[1], following[0]) for prev, following in zip(edges, edges[1:])]
    if any(b <= a for a, b in gaps) or not all(_same(a, -b) for (a,_),(_,b) in zip(gaps,reversed(gaps))):
        raise ValueError('The core segments must enclose a positive cladding gap centred at x=0, or two equal mirror-symmetric gaps.')
    separation = (sum(gaps[-1])-sum(gaps[0]))/2 if len(gaps)==2 else None
    core = {**left, 'size': {**left['size'], 'x': span}, 'position': {**left['position'], 'x': 0.}}
    return core, gaps[0][1]-gaps[0][0], separation


def _modal_config(scene, settings):
    """Translate exactly the bound physical boxes; never drop an extra hidden solid."""
    if scene['mode'] != 'draft-3d':
        raise ValueError('Finite-height modal studies require a 3D geometry scene.')
    if scene.get('connections'):
        raise ValueError('Circuit connections are outside the bounded two-port straight-guide study.')
    ids = settings.core_object_ids
    expected = set(ids)
    if settings.substrate_object_id is not None:
        expected.add(settings.substrate_object_id)
    if {o['id'] for o in scene['objects']} != expected:
        raise ValueError('Every scene solid must be bound as a modal core segment or substrate; check all object IDs.')
    materials = {m['id']: m for m in scene.get('materials', [])}
    boxes = {}
    for obj in scene['objects']:
        if obj['kind'] != 'box' or obj['rotation_deg'] != 0:
            raise ValueError('Modal studies admit only axis-aligned box cores and substrates.')
        material = materials.get(obj.get('material_id'))
        if material is not None and (material['model'] != 'constant-nk' or material['k'] != 0):
            raise ValueError('Modal studies require a constant, lossless scalar optical index on every bound object.')
        box = {key: obj[key] for key in SOLID_KEYS}
        if material is not None:
            box['refractive_index'] = material['n']
        boxes[obj['id']] = box
    core = boxes[ids[0]]
    gap = 0.
    separation = None
    if len(ids) > 1:
        core, gap, separation = _join_core([boxes[i] for i in ids], scene['domain']['x'])
    objects = []
    for obj in scene['objects']:
        if obj['id'] == ids[0]:
            objects.append({**core, 'id': 'core'})
        elif obj['id'] == settings.substrate_object_id:
            objects.append({**boxes[obj['id']], 'id': 'substrate'})
    geometry = {key: scene[key] for key in ('schema', 'units', 'name', 'mode', 'domain')}
    geometry.update(schema_version=1, objects=objects)
    params = settings.model_dump(exclude={'core_object_ids', 'substrate_object_id'})
    return ModalPortStudy(**params, geometry=geometry, device_kind=('straight','gap','gap_pair')[len(ids)-1],
                          gap_um=gap, gap_center_separation_um=separation)


def _import_modal(study):
    """Materialize a legacy study's implicit cladding gap in the shared scene."""
    scene = study.geometry.model_dump(by_alias=True)
    ids = ['core']
    if study.device_kind != 'straight':
        core = next(solid for solid in scene['objects'] if solid['id'] == 'core')
        centers = ([0.] if study.gap_center_separation_um is None
                   else [-study.gap_center_separation_um/2, study.gap_center_separation_um/2])
        half_span = scene['domain']['x']/2
        cuts = [-half_span, *(edge for center in centers for edge in (center-study.gap_um/2, center+study.gap_um/2)), half_span]
        segments = []
        for i, (low, high) in enumerate(zip(cuts[::2], cuts[1::2])):
            obj=copy.deepcopy(core)
            if i:
                role = 'right' if i == len(centers) else 'middle'
                obj.update(id='core-'+role, name=core['name'][:70]+' ('+role+')')
                ids.append(obj['id'])
            obj['size']['x'], obj['position']['x'] = high-low, (high+low)/2
            segments.append(obj)
        index=scene['objects'].index(core)
        scene['objects'][index:index+1]=segments
    params = study.model_dump(exclude={'geometry', 'gap_um', 'gap_center_separation_um', 'device_kind'})
    params.update(core_object_ids=ids, substrate_object_id='substrate' if study.substrate else None)
    return scene, {'id': 'ports-1', 'name': 'Finite-height two-port scattering', 'settings': params}


from .material_fit import FitOrigin


class Project(StrictModel):
    schema_name: Literal['isophotonix-project'] = Field(alias='schema')
    schema_version: Literal[1, 2]
    id: ID
    name: Name
    geometry: dict
    studies: list[ProjectStudy] = Field(max_length=64)
    material_library:list[FitOrigin]=Field(default_factory=list,max_length=32,exclude_if=lambda v:not v)
    material_fit: FitOrigin | None = Field(default=None, exclude_if=lambda v: v is None)
    process: dict | None = Field(default=None, exclude_if=lambda v: v is None)
    gds_hierarchy: dict | None = Field(default=None, exclude_if=lambda v: v is None)

    @field_validator('process')
    @classmethod
    def check_process(cls, value):
        return validate_process(value) if value is not None else None

    @field_validator('gds_hierarchy')
    @classmethod
    def check_hierarchy(cls, value):
        return validate_hierarchy(value) if value is not None else None


    @field_validator('schema_version', mode='before')
    @classmethod
    def integral_version(cls, value):
        if type(value) is not int:
            raise ValueError('Project schema_version must be an integer.')
        return value

    @field_validator('geometry')
    @classmethod
    def check_geometry(cls, value):
        return validate_geometry(value)

    @model_validator(mode='after')
    def unique_studies(self):
        if len({s.id for s in self.studies}) != len(self.studies):
            raise ValueError('Study IDs must be unique within a project.')
        if self.schema_version == 1 and any(isinstance(s.settings, (ProjectWaveguideSettings, ProjectPortSettings, FilmSettings, DbrSettings, PeriodicSettings, FdfdProjectSettings, SlabModeSettings, StripModeSettings, ElectrostaticSettings, EmeSettings, VectorEmeSettings, VectorCellSettings, BeamzPlanarSettings, ScalarWaveSettings)) for s in self.studies):
            raise ValueError('Specialized optical studies require project schema version 2.')
        if (self.process is not None or self.gds_hierarchy is not None) and self.schema_version < 2:
            raise ValueError('Process mappings and GDS hierarchy require project version 2.')
        material_ids=[entry.material_id for entry in self.material_library]
        if self.material_fit is not None:
            material_ids.append(self.material_fit.material_id)
        if len(material_ids)!=len(set(material_ids)):
            raise ValueError('Each fitted material in a project library needs a unique ID.')
        if material_ids and self.schema_version < 2:
            raise ValueError('A measured material provenance record requires project version 2.')
        if self.gds_hierarchy is not None and self.process is None:
            raise ValueError('A GDS cell hierarchy requires an explicit process mapping.')
        encoded = canonical_bytes(self.model_dump())
        if len(encoded) > MAX_PROJECT_BYTES:
            raise ValueError('Normalized project exceeds 4 MiB.')
        return self

    def compile(self, study_id=None):
        """Create an independent, validated execution snapshot from the current scene."""
        if study_id is None:
            if len(self.studies) != 1:
                raise ValueError('Select a study ID. Exactly one study is required for automatic selection.')
            study_id = self.studies[0].id
        for study in self.studies:
            if study.id == study_id:
                if isinstance(study.settings, ProjectWaveguideSettings):
                    return _native_waveguide(self.geometry, study.settings)
                if isinstance(study.settings, ProjectPortSettings):
                    return _modal_config(self.geometry, study.settings)
                if isinstance(study.settings,ScalarWaveSettings):
                    return ScalarWaveStudy(geometry=self.geometry,**study.settings.model_dump())
                if isinstance(study.settings, ElectrostaticSettings):
                    return ElectrostaticStudy(geometry=self.geometry, **study.settings.model_dump())
                if isinstance(study.settings,VectorCellSettings):
                    return VectorCellStudy(geometry=self.geometry,**study.settings.model_dump())
                if isinstance(study.settings,VectorEmeSettings):
                    return VectorEmeStudy(geometry=self.geometry,**study.settings.model_dump())
                if isinstance(study.settings,EmeSettings):
                    return EmeStudy(geometry=self.geometry,**study.settings.model_dump())
                if isinstance(study.settings,BeamzPlanarSettings):
                    return BeamzPlanarStudy(geometry=self.geometry,**study.settings.model_dump())
                if isinstance(study.settings,StripModeSettings):
                    return StripModeStudy(geometry=self.geometry,**study.settings.model_dump())
                if isinstance(study.settings,SlabModeSettings):
                    return SlabModeStudy(geometry=self.geometry,**study.settings.model_dump())
                if isinstance(study.settings, FdfdProjectSettings):
                    return compile_fdfd(self.geometry,study.settings)
                if isinstance(study.settings, PeriodicSettings):
                    return compile_periodic(self.geometry, study.settings)
                if isinstance(study.settings,DbrSettings):
                    return DbrStudy(geometry=self.geometry,**study.settings.model_dump())
                if isinstance(study.settings, FilmSettings):
                    return FilmStudy(geometry=self.geometry,**study.settings.model_dump())
                return LayoutStudy(geometry=self.geometry, **study.settings.model_dump())
        raise ValueError(f'Unknown project study: {study_id}')


class NewProjectRequest(StrictModel):
    name: Name
    geometry: dict | None = None


def new_project(name, geometry=None):
    if geometry is None:
        geometry = {'schema': 'isophotonix-geometry', 'schema_version': 2, 'name': 'Layout',
                    'units': 'um', 'domain': {'x': 8., 'y': 4., 'z': 4.}, 'mode': 'draft-3d',
                    'objects': [], 'components': [], 'materials': []}
    return Project(schema='isophotonix-project', schema_version=1, id=uuid4().hex,
                   name=name, geometry=geometry, studies=[])


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')


def normalize_project(value):
    """Migrate supported geometry, finite-field or two-port JSON deterministically."""
    if not isinstance(value, dict):
        raise ValueError('Expected an editable project, geometry, finite-layout or finite-height two-port JSON object.')
    if value.get('schema') == 'isophotonix-project':
        return Project.model_validate(value)
    studies = []
    version = 1
    if value.get('study_type') == 'waveguide-3d':
        native = Waveguide3DConfig.model_validate(value)
        geometry = native.geometry.model_dump(by_alias=True)
        studies.append({'id': 'guide-1', 'name': 'Finite-height waveguide field',
                        'settings': native.model_dump(exclude={'geometry'})})
        version = 2
    elif value.get('study_type') == 'waveguide-ports-3d':
        geometry, study = _import_modal(ModalPortStudy.model_validate(value))
        studies.append(study)
        version = 2
    elif value.get('study_type')=='periodic-fdfd':
        geometry,study=fdfd_project_from_config(value)
        studies.append(study);version=2
    elif value.get('study_type') in ('periodic-te','periodic-tm'):
        geometry, study = project_from_config(value)
        studies.append(study)
        version = 2
    elif value.get('study_type')=='scalar-angular-spectrum':
        native=ScalarWaveStudy.model_validate(value);geometry=native.geometry
        studies.append({'id':'wave-1','name':'Scalar wave propagation','settings':native.model_dump(exclude={'geometry'})});version=2
    elif value.get('study_type') == 'electrostatic-capacitance':
        native = ElectrostaticStudy.model_validate(value)
        geometry = native.geometry
        studies.append({'id': 'electrostatic-1', 'name': 'Dielectric capacitance',
                        'settings': native.model_dump(exclude={'geometry'})})
        version = 2
    elif value.get('study_type')=='vector-periodic-cell':
        native=VectorCellStudy.model_validate(value);geometry=native.geometry
        studies.append({'id':'vector-cell-1','name':'Doubly periodic polarization','settings':native.model_dump(exclude={'geometry'})});version=2
    elif value.get('study_type')=='vector-eme':
        native=VectorEmeStudy.model_validate(value);geometry=native.geometry
        studies.append({'id':'vector-eme-1','name':'Full-vector mode expansion','settings':native.model_dump(exclude={'geometry'})});version=2
    elif value.get('study_type')=='planar-eme':
        native=EmeStudy.model_validate(value);geometry=native.geometry
        studies.append({'id':'eme-1','name':'Finite-wall modal scattering','settings':native.model_dump(exclude={'geometry'})});version=2
    elif value.get('study_type')=='beamz-planar':
        native=BeamzPlanarStudy.model_validate(value);geometry=native.geometry
        studies.append({'id':'pulse-1','name':'Planar pulse propagation','settings':native.model_dump(exclude={'geometry'})});version=2
    elif value.get('study_type')=='strip-vector-modes':
        native=StripModeStudy.model_validate(value)
        geometry=native.geometry;studies.append({'id':'strip-mode-1','name':'Finite strip vector mode','settings':native.model_dump(exclude={'geometry'})});version=2
    elif value.get('study_type')=='slab-modes':
        native=SlabModeStudy.model_validate(value)
        geometry=native.geometry;studies.append({'id':'modes-1','name':'Guided slab modes','settings':native.model_dump(exclude={'geometry'})});version=2
    elif value.get('study_type') == 'dbr-cavity-1d':
        native=DbrStudy.model_validate(value)
        geometry=native.geometry
        studies.append({'id':'cavity-1','name':'Passive DBR cavity losses','settings':native.model_dump(exclude={'geometry'})})
        version=2
    elif value.get('study_type') == 'causal-film-1d':
        legacy=FilmStudy.model_validate(value)
        geometry=legacy.geometry
        studies.append({'id':'film-1','name':'Causal passive film','settings':legacy.model_dump(exclude={'geometry'})})
        version=2
    elif value.get('study_type') == 'layout-3d':
        legacy = LayoutStudy.model_validate(value)
        geometry = legacy.geometry
        settings = legacy.model_dump(exclude={'geometry'})
        studies.append({'id': 'field-1', 'name': 'Finite-layout field', 'settings': settings})
    else:
        geometry = validate_geometry(value)
    # Use only normalized content; repeated imports and JSON key reordering keep IDs stable.
    identifier = hashlib.sha256(canonical_bytes([geometry, studies])).hexdigest()[:32]
    return Project(schema='isophotonix-project', schema_version=version, id=identifier,
                   name=geometry['name'], geometry=geometry, studies=studies)


def parse_json(raw, *, max_bytes=MAX_PROJECT_BYTES):
    if len(raw) > max_bytes:
        raise ValueError(f'JSON exceeds {max_bytes // (1024*1024)} MiB.')

    def unique_pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON field.')
            result[key] = value
        return result

    def invalid_constant(_):
        raise ValueError('JSON contains a non-finite number.')

    try:
        return json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=invalid_constant)
    except RecursionError as exc:
        raise ValueError('Project JSON nesting exceeds the supported depth.') from exc


def read_project(path):
    with Path(path).open('rb') as stream:
        return normalize_project(parse_json(stream.read(MAX_PROJECT_BYTES + 1)))


def snapshot(project, study_id):
    data = canonical_bytes(project.model_dump())
    return data, {'id': project.id, 'name': project.name, 'study_id': study_id,
                  'sha256': hashlib.sha256(data).hexdigest()}
