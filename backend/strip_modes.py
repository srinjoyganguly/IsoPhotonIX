"""Project format for the fundamental vector mode of a finite-height rectangular guide."""
import math
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field,model_validator
from .strip_mode_geometry import strip_spec


class StripModeSettings(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid',allow_inf_nan=False)
    schema_version:Literal[17]=17
    study_type:Literal['strip-vector-modes']='strip-vector-modes'
    solver:Literal['mpb']
    device:Literal['cpu']
    core_object_id:str=Field(pattern='^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')
    cladding_index:float=Field(ge=1,lt=8)
    wavelength_um:float=Field(ge=.35,le=5)
    resolution:int=Field(ge=16,le=192)
    family:Literal['quasi-TE','quasi-TM']


class StripModeStudy(StripModeSettings):
    geometry:dict

    @model_validator(mode='after')
    def physical_scene(self):
        self.layout()
        return self

    def layout(self):
        result=strip_spec(self.model_dump())
        return dict(work_type='vector guided mode',stage_count=1,cells=result['nominal_cells'],
                    planning_memory_mib=128+math.ceil(result['nominal_cells']*1024/2**20),**result)


def strip_project(*,family='quasi-TE',resolution=48):
    from .project import normalize_project
    core,clad=math.sqrt(12.075663669334666),math.sqrt(2.1249983698346497)
    geometry=dict(schema='isophotonix-geometry',schema_version=2,name='500 × 220 nm rectangular silicon strip',
        units='um',mode='draft-3d',domain=dict(x=3.,y=3.,z=3.),materials=[],components=[],
        objects=[dict(id='strip-core',name='Rectangular core',kind='box',visible=True,rotation_deg=0.,
            position=dict(x=0.,y=0.,z=0.),size=dict(x=2.,y=.5,z=.22),refractive_index=core,
            radius=.25,inner_radius=0.)])
    return normalize_project(StripModeStudy(geometry=geometry,core_object_id='strip-core',family=family,
        cladding_index=clad,wavelength_um=1.55,resolution=resolution,solver='mpb',device='cpu').model_dump())
