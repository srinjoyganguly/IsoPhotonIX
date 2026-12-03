"""Symmetric dielectric slab, propagating along +x, bounded along y and invariant along z."""
import math
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field,model_validator

from .geometry_draft import validate_geometry

from .slab_mode_theory import physical


class SlabModeSettings(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    schema_version:Literal[11]=11
    study_type:Literal['slab-modes']='slab-modes'
    solver:Literal['mpb']
    device:Literal['cpu']
    core_object_id:str=Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')
    cladding_index:float=Field(ge=1,le=6)
    polarization:Literal['TE','TM']
    wavelength_um:list[float]=Field(min_length=1,max_length=17)
    mode_count:int=Field(ge=1,le=5)
    resolution:int=Field(ge=16,le=192)

    @model_validator(mode='after')
    def spectrum(self):
        if self.wavelength_um!=sorted(set(self.wavelength_um)) or any(not .35<=v<=5 for v in self.wavelength_um):
            raise ValueError('Use distinct increasing vacuum wavelengths between 0.35 and 5 µm.')
        return self


class SlabModeStudy(SlabModeSettings):
    geometry:dict

    @model_validator(mode='after')
    def scene(self):
        self.geometry=validate_geometry(self.geometry)
        physical(self.geometry,self)
        return self

    def layout(self):
        model=physical(self.geometry,self);n=model['grid_cells']
        return dict(work_type='guided-modes',cells=n,stage_count=len(self.wavelength_um),planning_memory_mib=96+math.ceil(n*self.mode_count*len(self.wavelength_um)*128/2**20),
                    modes_requested=self.mode_count,wavelengths=len(self.wavelength_um),**model)


def example_modes():
    geometry=dict(schema='isophotonix-geometry',schema_version=2,name='Symmetric dielectric slab modes',units='um',mode='draft-3d',
        domain=dict(x=4.,y=12.,z=2.),objects=[dict(id='slab',name='Slab core',kind='box',visible=True,rotation_deg=0.,
        refractive_index=2.,position=dict(x=0.,y=0.,z=0.),size=dict(x=4.,y=1.,z=2.),radius=.1,inner_radius=.05)],components=[],materials=[])
    return SlabModeStudy(geometry=geometry,core_object_id='slab',solver='mpb',device='cpu',cladding_index=1.44,
                         polarization='TE',resolution=64,mode_count=3,wavelength_um=[1.05,1.2,1.35,1.4,1.55])
