"""Canonical homogeneous scalar optical bench and ideal planar pupil settings."""
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field,model_validator
from .geometry_draft import validate_geometry
from .scalar_wave_model import physical


class PrimaryAstigmatism(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    kind:Literal['primary-astigmatism']
    rms_waves:float=Field(ge=-.30,le=.30)
    axis_deg:float=Field(ge=-180,le=180)


class ScalarWaveSettings(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    schema_version:Literal[13]=13
    study_type:Literal['scalar-angular-spectrum']='scalar-angular-spectrum'
    solver:Literal['angular-spectrum']
    device:Literal['cpu','gpu']
    wavelength_um:float=Field(ge=.35,le=3.)
    medium_index:float=Field(ge=1,le=4)
    points_x:int=Field(ge=32,le=512)
    points_y:int=Field(ge=32,le=512)
    padding_factor:int=Field(ge=1,le=4)
    distances_um:list[float]=Field(min_length=2,max_length=12)
    source_type:Literal['gaussian','uniform']
    waist_um:float|None
    aperture:Literal['none','circle','slit']
    aperture_width_um:float|None
    aperture_height_um:float|None
    focal_length_um:float|None
    aberration:PrimaryAstigmatism|None=Field(default=None,exclude_if=lambda value:value is None)


class ScalarWaveStudy(ScalarWaveSettings):
    geometry:dict

    @model_validator(mode='after')
    def check_physics(self):
        self.geometry=validate_geometry(self.geometry)
        physical(self.model_dump())
        return self

    def layout(self):
        return physical(self.model_dump())


def example_wave(kind='gaussian'):
    if kind not in ('gaussian','circle','slit','astigmatism'):
        raise ValueError('Select a Gaussian beam, circular pupil or finite slit.')
    aberration={'kind':'primary-astigmatism','rms_waves':.1,'axis_deg':25.} if kind=='astigmatism' else None
    if aberration:kind='circle'
    gauss=kind=='gaussian';L=32. if gauss else 48.
    scene=dict(schema='isophotonix-geometry',schema_version=2,name='Homogeneous scalar optical bench',mode='draft-3d',
               units='um',domain={'x':L,'y':L,'z':100.},objects=[],components=[],materials=[])
    return ScalarWaveStudy(geometry=scene,solver='angular-spectrum',device='cpu',wavelength_um=.6328,
        medium_index=1.,points_x=128 if gauss else 192,points_y=128 if gauss else 192,padding_factor=2 if gauss else 3,
        distances_um=[0.,20.,45.,90.] if gauss else [0.,40.,80.],source_type='gaussian' if gauss else 'uniform',
        waist_um=3. if gauss else None,aperture='none' if gauss else kind,
        aperture_width_um={'gaussian':None,'circle':12.,'slit':8.}[kind],aperture_height_um=16. if kind=='slit' else None,
        focal_length_um=None if gauss else 80.,aberration=aberration)
