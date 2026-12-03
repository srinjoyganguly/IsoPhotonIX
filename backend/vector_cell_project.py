"""A finite-height post bound to an editable, doubly periodic optical unit cell."""
import math
from typing import Literal

from pydantic import BaseModel,ConfigDict,Field,model_validator

from .geometry_draft import validate_geometry
from .vector_periodic_cell import example,physical_spec


class VectorCellSettings(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid',allow_inf_nan=False)
    schema_version:Literal[24]=24
    study_type:Literal['vector-periodic-cell']='vector-periodic-cell'
    solver:Literal['meep']
    device:Literal['cpu']
    post_id:str=Field(min_length=1,max_length=80)
    wavelength_um:float=Field(gt=.2,le=6.)
    resolution:int=Field(ge=12,le=96)


class VectorCellStudy(VectorCellSettings):
    geometry:dict

    @model_validator(mode='after')
    def physical(self):
        self.geometry=validate_geometry(self.geometry)
        physical_spec(self.geometry,self.post_id,self.wavelength_um,self.resolution)
        return self

    def layout(self):
        s=physical_spec(self.geometry,self.post_id,self.wavelength_um,self.resolution)
        r=s['resolution'];n=round(s['period_um']*r)
        nz=round((s['height_um']+2.5*s['wavelength_um'])*r)
        cells=n*n*nz
        return dict(work_type='doubly periodic vector Maxwell',grid=[n,n,nz],cells=cells,stage_count=4,
                    planning_memory_mib=320+math.ceil(cells*720/2**20),period_um=s['period_um'],
                    excitation='Independent normally incident x and y polarizations',boundaries='Periodic x/y, PML z',
                    measurement='Signed zero-order reflection and transmission and actual transmitted E-plane samples')


def starter():
    spec=example()
    scene=dict(schema='isophotonix-geometry',schema_version=1,units='um',mode='draft-3d',name='Doubly periodic dielectric post',
               domain=dict(x=1.,y=1.,z=4.115),
               objects=[dict(id='post',name='Dielectric post',kind='box',visible=True,position=dict(x=0.,y=0.,z=0.),
                        size=dict(x=spec['width_um'],y=spec['length_um'],z=spec['height_um']),radius=1.,inner_radius=0.,
                        rotation_deg=spec['rotation_deg'],refractive_index=spec['index'])])
    return VectorCellStudy(solver='meep',device='cpu',post_id='post',wavelength_um=1.55,resolution=25,geometry=scene)
