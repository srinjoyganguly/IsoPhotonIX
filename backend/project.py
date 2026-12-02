"""Portable project v1. Editable geometry is bound to a study only at execution."""
import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, StringConstraints, field_validator, model_validator

from .geometry_draft import validate_geometry
from .layout_study import LayoutSettings, LayoutStudy
from .study3d import StrictModel

MAX_PROJECT_BYTES = 4 * 1024 * 1024
ID = Annotated[str, StringConstraints(pattern=r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120, pattern=r'^[^\x00-\x1f\x7f]+$')]


class ProjectStudy(StrictModel):
    id: ID
    name: Name
    settings: LayoutSettings


class Project(StrictModel):
    schema_name: Literal['isophotonix-project'] = Field(alias='schema')
    schema_version: Literal[1]
    id: ID
    name: Name
    geometry: dict
    studies: list[ProjectStudy] = Field(max_length=64)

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
    """Migrate scene-only or finite-layout JSON deterministically; refuse other inputs."""
    if not isinstance(value, dict):
        raise ValueError('Expected a project, geometry or finite-layout JSON object.')
    if value.get('schema') == 'isophotonix-project':
        return Project.model_validate(value)
    studies = []
    if value.get('study_type') == 'layout-3d':
        legacy = LayoutStudy.model_validate(value)
        geometry = legacy.geometry
        settings = legacy.model_dump(exclude={'geometry'})
        studies.append({'id': 'field-1', 'name': 'Finite-layout field', 'settings': settings})
    else:
        geometry = validate_geometry(value)
    # Use only normalized content; repeated imports and JSON key reordering keep IDs stable.
    identifier = hashlib.sha256(canonical_bytes([geometry, studies])).hexdigest()[:32]
    return Project(schema='isophotonix-project', schema_version=1, id=identifier,
                   name=geometry['name'], geometry=geometry, studies=studies)


def parse_json(raw):
    if len(raw) > MAX_PROJECT_BYTES:
        raise ValueError('Project JSON exceeds 4 MiB.')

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
