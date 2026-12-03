"""Project configuration for finite-height bidirectional vector eigenmode expansion."""
import math
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field,model_validator
from .geometry_draft import validate_geometry
from .vector_eme_geometry import vector_spec


class VectorEmeSettings(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid',allow_inf_nan=False)
    schema_version:Literal[23]=23
    study_type:Literal['vector-eme']='vector-eme'
    solver:Literal['vector-eme']
    device:Literal['cpu']
    section_object_ids:list[str]=Field(min_length=1,max_length=24)
    background_index:float=Field(ge=1,le=6)
    background_k:float=Field(default=0.,ge=0.,le=.5)
    wavelength_um:list[float]=Field(min_length=1,max_length=13)
    resolution:int=Field(ge=8,le=128)
    mode_count:int=Field(ge=1,le=32)
    auxiliary_mode_count:int=Field(default=0,ge=0,le=63,exclude_if=lambda value:value==0)
    mirror_sector:Literal["even-even","even-odd","odd-even","odd-odd"]|None=Field(default=None,exclude_if=lambda v:v is None)
    guess_index:float=Field(gt=0,le=10)
    pml_um:float=Field(ge=0.,le=3.)
    field_wavelength_index:int=Field(default=0,ge=0,le=12)

    @model_validator(mode='after')
    def controls(self):
        if self.wavelength_um!=sorted(set(self.wavelength_um)) or not .35<=min(self.wavelength_um)<=max(self.wavelength_um)<=5:
            raise ValueError('Use distinct increasing vacuum wavelengths in 0.35–5 µm.')
        if self.field_wavelength_index>=len(self.wavelength_um) or len(set(self.section_object_ids))!=len(self.section_object_ids):
            raise ValueError('Select an existing field wavelength and bind each section once.')
        return self


class VectorEmeStudy(VectorEmeSettings):
    geometry:dict
    @model_validator(mode='after')
    def scene(self):
        self.geometry=validate_geometry(self.geometry)
        vector_spec(self.model_dump())
        return self

    def layout(self):
        spec=vector_spec(self.model_dump());ny,nz=spec['grid'];k=self.mode_count+self.auxiliary_mode_count
        return dict(work_type='full-vector mode expansion',cells=ny*nz,stage_count=len(self.wavelength_um)*len(spec['sections']),
                    planning_memory_mib=256+math.ceil((4600+96*k*len(spec['sections']))*ny*nz/2**20),
                    modes=k,sections=len(spec['sections']),fields='all six native staggered E/H components')


def vector_example(kind='step',resolution=24,modes=2,auxiliary_modes=0):
    if kind not in ('step','uniform','lossy'):raise ValueError('Choose a step, uniform strip or absorbing guide.')
    from .eme_project import example_eme
    # Reuse the editable box geometry and portable project format of the finite-wall guide.
    seed=example_eme('step' if kind=='step' else 'uniform').geometry
    seed['name']='Finite-height vector '+kind
    seed['domain']=dict(x=40.,y=3.,z=3.)
    ids=[]
    for i,o in enumerate(seed['objects']):
        o['size']=dict(x=20. if kind=='step' else 40.,y=.5 if i==0 else .46,z=.22)
        o['position']=dict(x=(-10. if i==0 else 10.) if kind=='step' else 0.,y=0.,z=0.)
        o['refractive_index']=12.075663669334666**.5;ids.append(o['id'])
    if kind=='lossy':
        from .geometry_draft import validate_material
        mat=validate_material(dict(id='silicon-control',name='Lossy silicon control',model='constant-nk',n=12.075663669334666**.5,k=.001,reference_wavelength_um=1.55,source='Synthetic passive loss control',notes='Constant k for local verification.'))
        seed['materials']=[mat];seed['objects'][0]['material_id']=mat['id']
    return VectorEmeStudy(solver='vector-eme',device='cpu',section_object_ids=ids,background_index=2.1249983698346497**.5,
                        wavelength_um=[1.55],resolution=resolution,mode_count=modes,auxiliary_mode_count=auxiliary_modes,guess_index=3.50,
                        pml_um=.4 if kind=='lossy' else 0.,geometry=seed)
