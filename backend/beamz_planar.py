"""Portable project settings for a left-launched planar BeamZ time-domain simulation."""
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field,model_validator
from .beamz_planar_geometry import physical
from .geometry_draft import validate_geometry


class BeamzPlanarSettings(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    schema_version:Literal[12]=12
    study_type:Literal['beamz-planar']='beamz-planar'
    solver:Literal['beamz']
    device:Literal['cpu','gpu']
    input_core_object_id:str=Field(min_length=1,max_length=80)
    output_core_object_id:str=Field(min_length=1,max_length=80)
    cladding_index:float=Field(ge=1,le=5)
    source_x_um:float
    input_plane_x_um:float
    output_plane_x_um:float
    aperture_um:float=Field(gt=0,le=12)
    wavelength_um:list[float]=Field(min_length=1,max_length=9)
    resolution:int=Field(ge=12,le=96)
    pml_um:float=Field(ge=.4,le=2)
    duration_fs:float=Field(ge=100,le=600)

    @model_validator(mode='after')
    def band(self):
        w=self.wavelength_um
        if w!=sorted(set(w)) or min(w)<.5 or max(w)>3 or max(w)/min(w)>1.22:
            raise ValueError('Use distinct increasing vacuum wavelengths from 0.5 to 3 µm within a 22% band.')
        return self


class BeamzPlanarStudy(BeamzPlanarSettings):
    geometry:dict

    @model_validator(mode='after')
    def compile_scene(self):
        self.geometry=validate_geometry(self.geometry)
        physical(self.model_dump())
        return self

    def layout(self):
        return {**physical(self.model_dump()),'work_type':'planar-propagation'}


def example_planar(gap=.125, *, width=1., insert_index=None):
    if insert_index is not None and gap<=0:
        raise ValueError('An inserted segment needs a positive length.')
    if not 0<=gap<8 or not 0<width<4.5:
        raise ValueError('The segment and strip must fit the 8 µm domain and 4.5 µm receiver.')
    if insert_index is not None and not 1<=insert_index<=5:
        raise ValueError('The inserted segment index must be between 1 and 5.')
    def block(id,name,pos,length):
        return dict(id=id,name=name,kind='box',visible=True,rotation_deg=0.,refractive_index=2.,position=dict(x=pos,y=0.,z=0.),
                    size=dict(x=length,y=width,z=1.),radius=.1,inner_radius=.05)
    reach=4-gap/2
    rows=[block('launch','Input strip',-4+reach/2,reach),block('receive','Output strip',4-reach/2,reach)] if gap else [block('launch','Uniform strip',0.,8.)]
    if insert_index is not None:
        segment=block('segment','Index perturbation',0.,gap)
        segment['refractive_index']=float(insert_index)
        rows.append(segment)
    geometry=dict(schema='isophotonix-geometry',schema_version=2,name='Planar pulse circuit',units='um',mode='draft-3d',
                  domain=dict(x=8.,y=6.,z=1.),objects=rows,components=[],materials=[])
    return BeamzPlanarStudy(geometry=geometry,solver='beamz',device='cpu',input_core_object_id='launch',output_core_object_id='receive' if gap else 'launch',
        cladding_index=1.44,source_x_um=-2.5,input_plane_x_um=-1.,output_plane_x_um=1.,aperture_um=4.5,
        pml_um=.75,wavelength_um=[1.5,1.55,1.6],resolution=24,duration_fs=220.)
