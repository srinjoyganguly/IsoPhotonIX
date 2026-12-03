"""Bounded scalar frequency-domain diffraction at physical faces of a lossless periodic cell."""
from math import floor, radians, sin
from typing import Literal
from pydantic import Field, model_validator

from .periodic import GratingLayer, PeriodicTE, _Strict
from .periodic_project import periodic_layers, project_from_config


class FdfdSettings(_Strict):
    schema_version: Literal[16] = 16
    study_type: Literal['periodic-fdfd'] = 'periodic-fdfd'
    solver: Literal['fdfd'] = 'fdfd'
    device: Literal['cpu']
    cells_per_period: int = Field(ge=32,le=192)
    top_index: float = Field(ge=1.,le=8.)
    bottom_index: float = Field(ge=1.,le=8.)
    incidence_deg: float = Field(default=0.,ge=-45.,le=45.)
    wavelength_um: list[float] = Field(min_length=1,max_length=9)
    field_wavelength_index: int = Field(default=0,ge=0)


class FdfdProjectSettings(FdfdSettings):
    background_index: float = Field(ge=1.,le=8.)


class FdfdStudy(FdfdSettings):
    period_um: float = Field(gt=.02,le=50.)
    layers: list[GratingLayer] = Field(min_length=1,max_length=16)

    def layout(self):
        from .fdfd_geometry import native_cell
        return native_cell(self.model_dump()).layout()

    @model_validator(mode='after')
    def resolved_grid(self):
        self.layout()
        return self


def compile_fdfd(scene,settings):
    period,layers=periodic_layers(scene,settings.background_index)
    return FdfdStudy(**settings.model_dump(exclude={'background_index'}),period_um=period,layers=layers)


def add_fdfd_study(project,study_id,cells_per_period,target):
    from .project import normalize_project
    original=normalize_project(project.model_dump() if hasattr(project,'model_dump') else project)
    if target!='fdfd/cpu':
        raise ValueError('Explicitly select the FDFD CPU execution target.')
    source=next((s for s in original.studies if s.id==study_id),None)
    if source is None or source.settings.study_type!='periodic-te':
        raise ValueError('Choose an existing TE periodic diffraction study with Ey along the invariant bars.')
    values=source.settings.model_dump(exclude={'schema_version','study_type','solver','device','half_orders'})
    if values['field_wavelength_index'] is None:
        values['field_wavelength_index']=len(values['wavelength_um'])//2
    step=FdfdProjectSettings(**values,device='cpu',cells_per_period=cells_per_period)
    compile_fdfd(original.geometry,step)
    if any(s.settings.model_dump()==step.model_dump() for s in original.studies):
        raise ValueError('This project already contains the same frequency-domain mesh and physical study.')
    payload=original.model_dump()
    existing={s.id for s in original.studies}
    index=1
    while f'fdfd-{index}' in existing:index+=1
    payload['studies'].append({'id':f'fdfd-{index}','name':f'Frequency-domain diffraction · {cells_per_period} cells/period','settings':step.model_dump()})
    return normalize_project(payload)


def fdfd_project_from_config(config):
    spec=FdfdStudy.model_validate(config)
    offset=spec.top_index*abs(sin(radians(spec.incidence_deg)))
    orders=max(1,floor((max(spec.top_index,spec.bottom_index)+offset)*spec.period_um/min(spec.wavelength_um)))
    common=spec.model_dump(exclude={'schema_version','study_type','solver','cells_per_period'})
    spectral=PeriodicTE(**common,half_orders=orders)
    scene,base=project_from_config(spectral.model_dump())
    settings=spec.model_dump(exclude={'layers','period_um'})
    settings['background_index']=base['settings']['background_index']
    return scene,{'id':'fdfd-1','name':'Frequency-domain diffraction','settings':settings}
