"""Editable full-width electrode capacitance with an explicit static dielectric map."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .electrostatic_model import physical
from .electrostatic_solver import prepare_electrostatic
from .geometry_draft import validate_geometry

StaticEpsilon = Annotated[float,Field(gt=0,le=10000)]


class ElectrostaticSettings(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    schema_version: Literal[15] = 15
    study_type: Literal['electrostatic-capacitance'] = 'electrostatic-capacitance'
    solver: Literal['electrostatic-fvm']
    device: Literal['cpu']
    bottom_V: float = Field(ge=-1000,le=1000)
    top_V: float = Field(ge=-1000,le=1000)
    background_epsilon_r: StaticEpsilon
    static_epsilon_by_id: dict[str, StaticEpsilon] = Field(max_length=128)
    ny: int = Field(ge=4,le=512)
    nz: int = Field(ge=4,le=512)

    @model_validator(mode='after')
    def measurable_bias(self):
        if abs(self.top_V-self.bottom_V)<1e-6:
            raise ValueError('Use an electrode potential difference of at least one microvolt.')
        return self


class ElectrostaticStudy(ElectrostaticSettings):
    geometry: dict

    @model_validator(mode='after')
    def check_geometry(self):
        self.geometry = validate_geometry(self.geometry)
        if self.geometry['mode'] != 'draft-3d':
            raise ValueError('Select a 3D design with an invariant dielectric cross section.')
        prepare_electrostatic(physical(self.model_dump()))
        return self

    def layout(self):
        cells=self.ny*self.nz
        return {'work_type':'electrostatic-capacitance','cells':cells,'ny':self.ny,'nz':self.nz,
                'planning_memory_mib':max(64,(cells*1500+2**20-1)//2**20),
                'planning_disk_mib':max(16,(cells*112+2**20-1)//2**20)}


def example_capacitance():
    from .component_library import build_component
    scene=build_component('strip',{'length_um':4.,'width_um':1.5,'height_um':.75},
                          {'y':-.25,'z':-.125})['geometry']
    # The optical display material and static dielectric coefficients have independent physical meanings.
    scene.update(domain={'x':4.,'y':4.,'z':2.}, name='Dielectric-loaded electrodes')
    key=scene['objects'][0]['id']
    return ElectrostaticStudy(geometry=scene,solver='electrostatic-fvm',device='cpu',ny=64,nz=32,
                              bottom_V=0.,top_V=1.,background_epsilon_r=1.,static_epsilon_by_id={key:4.})
