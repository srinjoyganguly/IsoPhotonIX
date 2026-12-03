"""Bind an editable longitudinal DBR stack to the bounded passive cavity worker."""
from typing import Literal
from pydantic import Field,model_validator,field_validator

from .dbr_cavity import design,compile_scene
from .geometry_draft import validate_geometry
from .study3d import StrictModel


class RateSettings(StrictModel):
    sheet_gain_slope_m2_s: float=Field(ge=1e-5,le=1e-3)
    transparency_m2: float=Field(ge=1e15,le=5e17)
    carrier_lifetime_ns: float=Field(ge=.1,le=10.)
    injection_efficiency: float=Field(ge=.05,le=1.)
    spontaneous_fraction: float=Field(ge=1e-8,le=.1)
    current_density_a_m2: list[float]=Field(min_length=2,max_length=81)
    step_current_density_a_m2: float=Field(ge=0.,le=1e9)
    step_duration_ns: float=Field(ge=.01,le=50.)
    trace_points: int=Field(ge=51,le=10001)
    @field_validator('current_density_a_m2')
    @classmethod
    def increasing(cls,drive):
        if any(v<0 or v>1e9 for v in drive) or any(y<=x for x,y in zip(drive,drive[1:])):
            raise ValueError('Enter strictly increasing current densities in [0, 1e9] A/m².')
        return drive


class DbrSettings(StrictModel):
    schema_version: Literal[10]=10
    study_type: Literal['dbr-cavity-1d']='dbr-cavity-1d'
    active_model: RateSettings | None=Field(default=None,exclude_if=lambda v:v is None)
    core_object_id: str=Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')
    sigma_d_per_um: float=Field(ge=0.,le=.10)
    resolution: Literal[64,128,256]=256
    solver: Literal['meep']
    device: Literal['cpu']


class DbrStudy(DbrSettings):
    geometry: dict

    @model_validator(mode='after')
    def validate_stack(self):
        self.geometry=validate_geometry(self.geometry)
        compile_scene(self.model_dump())
        return self

    def layout(self):
        cells=6*self.resolution
        return dict(cells=cells,maximum_steps_per_stage=round((8/.13+110)*2*self.resolution)+3,
                    stage_count=1,planning_memory_mib=max(1.,cells*1024/2**20))


def example_dbr(left_pairs=3,right_pairs=3):
    cfg=design(left_pairs,right_pairs,256,.04);objects=[]
    for layer in cfg['layers']:
        objects.append(dict(id=layer['role'],name=layer['role'],kind='box',visible=True,
            position=dict(x=0.,y=0.,z=layer['center_um']),size=dict(x=2.,y=2.,z=layer['thickness_um']),
            radius=1.,inner_radius=0.,rotation_deg=0.,refractive_index=layer['index']))
    geometry=dict(schema='isophotonix-geometry',schema_version=2,units='um',mode='draft-3d',
        name='Passive DBR cavity',domain=dict(x=2.,y=2.,z=6.),objects=objects,materials=[],components=[])
    return DbrStudy(geometry=geometry,core_object_id='cavity',sigma_d_per_um=.04,solver='meep',device='cpu')


def example_active_dbr():
    config=example_dbr().model_dump()
    config['active_model']=dict(sheet_gain_slope_m2_s=.0002,transparency_m2=1e17,carrier_lifetime_ns=1.,
        injection_efficiency=.8,spontaneous_fraction=.0001,current_density_a_m2=[0.,1e7,2e7,3e7,3.5e7,4e7,6e7,8e7],
        step_current_density_a_m2=6e7,step_duration_ns=12.,trace_points=2401)
    return DbrStudy.model_validate(config)
