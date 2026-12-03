"""Editable finite-wall TE mode matching. The physical cross sections come from the project solids."""
from math import ceil
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .geometry_draft import validate_geometry


class EmeSettings(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    schema_version:Literal[14]=14
    study_type:Literal['planar-eme']='planar-eme'
    solver:Literal['eigenmode-expansion']
    device:Literal['cpu']
    section_object_ids:list[str]=Field(min_length=1,max_length=34)
    cladding_index:float=Field(ge=1,le=6)
    left_plane_x_um:float
    right_plane_x_um:float
    wavelength_um:list[float]=Field(min_length=1,max_length=13)
    mode_count:int=Field(ge=1,le=64)
    resolution:int=Field(ge=12,le=192)
    field_wavelength_index:int=Field(ge=0,le=12)
    field_x_samples:int=Field(ge=33,le=321)

    @model_validator(mode='after')
    def controls(self):
        if len(set(self.section_object_ids))!=len(self.section_object_ids):
            raise ValueError('Bind every physical section exactly once in left-to-right order.')
        if self.wavelength_um!=sorted(set(self.wavelength_um)) or not .35<=min(self.wavelength_um)<=max(self.wavelength_um)<=5:
            raise ValueError('Use distinct increasing vacuum wavelengths between 0.35 and 5 µm.')
        if self.field_wavelength_index>=len(self.wavelength_um):
            raise ValueError('Select a field wavelength from the requested spectrum.')
        return self


def physical(cfg):
    g=cfg['geometry'];domain=g['domain']
    if g['mode']!='draft-3d' or g.get('connections'):
        raise ValueError('Use a dielectric strip layout with explicit longitudinal sections.')
    objects={o['id']:o for o in g['objects']}
    if set(objects)!=set(cfg['section_object_ids']):
        raise ValueError('Bind all solids in the scene; every section contributes to the physical problem.')
    materials={m['id']:m for m in g.get('materials',[])}
    left_plane,right_plane=cfg['left_plane_x_um'],cfg['right_plane_x_um']
    if not -domain['x']/2<=left_plane<right_plane<=domain['x']/2:
        raise ValueError('Order the two reference planes inside the x domain.')
    sections=[]
    for object_id in cfg['section_object_ids']:
        obj=objects[object_id];pos=obj['position'];size=obj['size']
        if obj['kind']!='box' or abs(obj['rotation_deg'])>1e-9 or abs(pos['z'])>1e-9 or abs(size['z']-domain['z'])>1e-9:
            raise ValueError('Each section must be an unrotated rectangular box invariant over the full z extent.')
        if abs(pos['y'])+size['y']/2>domain['y']/2+1e-9:
            raise ValueError('A section crosses the physical transverse PEC sidewall.')
        n=obj['refractive_index']
        if obj.get('material_id'):
            material=materials[obj['material_id']]
            if material['model']!='constant-nk' or material['k']!=0:
                raise ValueError('Finite-wall TE mode matching requires isotropic, lossless, constant-index material.')
            n=material['n']
        a,b=pos['x']-size['x']/2,pos['x']+size['x']/2
        if a < -domain['x']/2-1e-8 or b > domain['x']/2+1e-8:
            raise ValueError('A section extends beyond the x domain.')
        if sections:
            if abs(a-sections[-1]['right_um'])>1e-8:
                raise ValueError('Ordered section faces must touch exactly; close gaps or overlaps in the design.')
            a=sections[-1]['right_um']
        sections.append(dict(object_id=object_id,left_um=a,right_um=b,width_um=size['y'],center_y_um=pos['y'],index=n))
    if not (sections[0]['left_um']-1e-9<=left_plane<sections[0]['right_um']-1e-9 and sections[-1]['left_um']+1e-9<right_plane<=sections[-1]['right_um']+1e-9):
        raise ValueError('Place each reference plane inside its own terminal box, beyond the final internal interface.')
    sections[0]['left_um']=left_plane;sections[-1]['right_um']=right_plane
    ny=ceil(domain['y']*cfg['resolution']-1e-10);k=cfg['mode_count'];nw=len(cfg['wavelength_um'])
    if not 16<=ny<=512 or k>ny-1:
        raise ValueError('Use 16 to 512 transverse cells and at most one mode per interior unknown.')
    if min(s['width_um'] for s in sections)*ny/domain['y']<4:
        raise ValueError('Resolve each dielectric section width with at least four transverse cells.')
    sections_unique=len({(s['center_y_um'],s['width_um'],s['index']) for s in sections})
    if nw*(sections_unique*ny**3+len(sections)*8*k**3)>8e9:
        raise ValueError('Reduce the transverse mesh, number of distinct sections, modes or wavelengths to fit the local CPU budget.')
    return dict(sections=sections,span_y_um=domain['y'],cladding_index=cfg['cladding_index'],transverse_cells=ny,
                mode_count=k,field_x_samples=cfg['field_x_samples'],field_wavelength_index=cfg['field_wavelength_index'])


class EmeStudy(EmeSettings):
    geometry:dict

    @model_validator(mode='after')
    def compile(self):
        self.geometry=validate_geometry(self.geometry)
        physical(self.model_dump())
        return self

    def layout(self):
        p=physical(self.model_dump());ny=p['transverse_cells'];k=p['mode_count'];ns=len(p['sections']);nw=len(self.wavelength_um)
        memory=96+ceil((64*ny**2+48*ns*k**2+32*ny*k*ns+128*ny*self.field_x_samples)/2**20)
        return dict(work_type='planar-eme',cells=ny,stage_count=nw,planning_memory_mib=memory,
                    modes_requested=k,wavelengths=nw,section_count=ns,**p)


def example_eme(kind='step',segments=8):
    if kind=='uniform':
        blocks=[(-4,4,4.,1.5)]
    elif kind=='fresnel':
        blocks=[(-4,0,4.,1.5),(0,4,4.,2.)]
    elif kind=='step':
        blocks=[(-4,0,1.,2.4),(0,4,.5,2.4)]
    elif kind=='taper' and 2<=segments<=32:
        blocks=[(-4,-.5,1.,2.4)]
        for i in range(segments):
            blocks.append((-.5+i/segments,-.5+(i+1)/segments,1.-.5*(i+.5)/segments,2.4))
        blocks.append((.5,4,.5,2.4))
    else:
        raise ValueError('Choose a uniform guide, step, index interface or 2 to 32 physical taper sections.')
    objects=[]
    for i,(a,b,w,n) in enumerate(blocks):
        objects.append(dict(id='section-'+str(i+1),name=f'Section {i+1}',kind='box',visible=True,rotation_deg=0.,
                            position=dict(x=(a+b)/2,y=0.,z=0.),size=dict(x=b-a,y=w,z=1.),radius=.1,inner_radius=.05,refractive_index=n))
    geometry=dict(schema='isophotonix-geometry',schema_version=2,name='Finite-wall dielectric '+kind,units='um',mode='draft-3d',
                  domain=dict(x=8.,y=4.,z=1.),materials=[],components=[],objects=objects)
    return EmeStudy(solver='eigenmode-expansion',device='cpu',section_object_ids=[o['id'] for o in objects],cladding_index=1.,
                    left_plane_x_um=-1.,right_plane_x_um=1.,wavelength_um=[1.5,1.55,1.6],mode_count=24,resolution=48,
                    field_wavelength_index=1,field_x_samples=129,geometry=geometry)
