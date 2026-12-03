"""Turn a finite straight protected mask into an editable exact trapezoidal strip or partially etched rib."""
import hashlib
import base64
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from .gds_exchange import MAX_GDS_BYTES
from .geometry_draft import validate_geometry,validate_material
from .project import canonical_bytes,normalize_project
from .layout_study import LayoutStudy


class MaskRail(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    center_um:float=Field(ge=-50,le=50)
    mask_width_um:float=Field(ge=.001,le=50)


class EtchProfile(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False,populate_by_name=False)
    format:Literal['isophotonix-etched-profile']=Field(alias='schema')
    schema_version:Literal[1]
    rails:list[MaskRail]=Field(min_length=1,max_length=24)
    material:dict
    cladding_index:float=Field(ge=1,le=2.5)
    film_height_um:float=Field(ge=.01,le=5)
    etch_depth_um:float=Field(ge=.001,le=5)
    sidewall_angle_deg:float=Field(ge=-60,le=60)
    side_bias_um:float=Field(ge=-2,le=2)
    wafer_width_um:float=Field(ge=.01,le=50)
    length_um:float=Field(ge=.1,le=50)

    @model_validator(mode='after')
    def physical(self):
        self.material=validate_material(self.material)
        if self.material['model']!='constant-nk' or self.material['k']!=0 or not self.cladding_index<self.material['n']<=5:
            raise ValueError('Use a lossless constant-index guiding film with index above the surrounding cladding and at most five.')
        floor=self.film_height_um-self.etch_depth_um
        if floor<0 or 0<floor<.001-1e-12:
            raise ValueError('The etch cannot exceed the film. A partial etch must leave at least 1 nm of film.')
        previous=None
        for row in self.sections():
            width=min(row['top_width_um'],row['base_width_um'])
            if width<.001-1e-12:
                raise ValueError('Etch angle or lateral bias would pinch a rail to below 1 nm.')
            limit=max(row['top_width_um'],row['base_width_um'])/2
            left,right=row['center_um']-limit,row['center_um']+limit
            if left < -self.wafer_width_um/2-1e-12 or right>self.wafer_width_um/2+1e-12:
                raise ValueError('The complete biased rail and both sidewalls must lie within the wafer width.')
            if previous is not None and left-previous<.001-1e-12:
                raise ValueError('A top or base gap closes or falls below 1 nm. This recipe requires distinct rails.')
            previous=right
        return self

    def sections(self):
        shift=self.etch_depth_um*math.tan(math.radians(self.sidewall_angle_deg))
        rows=[]
        for rail in sorted(self.rails,key=lambda r:r.center_um):
            top=rail.mask_width_um+2*self.side_bias_um
            rows.append({'center_um':rail.center_um,'mask_width_um':rail.mask_width_um,'top_width_um':top,'base_width_um':top+2*shift})
        return rows


def example_profile():
    return {'schema':'isophotonix-etched-profile','schema_version':1,'rails':[{'center_um':0.,'mask_width_um':.625}],
        'material':{'id':'etched-film','name':'Ideal silicon film','model':'constant-nk','n':3.48,'k':0.,
                    'reference_wavelength_um':1.55,'source':'Declared constant real index for the etched-profile benchmark.',
                    'notes':'Lossless at the design wavelength; no dispersion model.'},
        'cladding_index':1.44,'film_height_um':.4,'etch_depth_um':.25,'sidewall_angle_deg':15.,'side_bias_um':.01,
        'wafer_width_um':1.5,'length_um':2.}


def build_profile(value):
    recipe=EtchProfile.model_validate(value)
    top=recipe.film_height_um/2
    floor=recipe.film_height_um-recipe.etch_depth_um
    rows=recipe.sections();objects=[]
    def solid(ident,name,kind,x,y,width,height):
        return dict(id=ident,name=name,kind=kind,visible=True,position=dict(x=x,y=y,z=0.),
            size=dict(x=width,y=height,z=recipe.length_um),radius=.1,inner_radius=.05,rotation_deg=0.,
            refractive_index=recipe.material['n'],material_id=recipe.material['id'])
    area=floor*recipe.wafer_width_um
    if floor>0:
        objects.append(solid('retained-slab','Retained film','box',0.,-top+floor/2,recipe.wafer_width_um,floor))
    d=recipe.etch_depth_um
    for i,row in enumerate(rows):
        t,b=row['top_width_um'],row['base_width_um']
        obj=solid(f'etched-rail-{i+1}',f'Etched rail {i+1}','polygon',row['center_um'],top-d/2,max(t,b),d)
        obj['vertices']=[dict(x=x,y=y) for x,y in [(-b/2,-d/2),(b/2,-d/2),(t/2,d/2),(-t/2,d/2)]]
        obj['holes']=[];objects.append(obj);area+=d*(t+b)/2
    scene=validate_geometry(dict(schema='isophotonix-geometry',schema_version=2,name='Etched rib cross section',mode='draft-3d',units='um',
        domain=dict(x=max(3.5,recipe.wafer_width_um+2),y=max(2.5,recipe.film_height_um+1.8),z=max(4.,recipe.length_um+1.8)),
        objects=objects,components=[],materials=[recipe.material]))
    canonical=recipe.model_dump(by_alias=True)
    report={'rails':rows,'wafer_vertical_axis':'+y','propagation_axis':'+z','lateral_axis':'+x',
            'top_y_um':top,'ledge_y_um':top-d,'bottom_y_um':-top,'retained_slab_height_um':floor,
            'retained_cross_section_um2':area,'retained_volume_um3':area*recipe.length_um,
            'recipe_sha256':hashlib.sha256(canonical_bytes(canonical)).hexdigest(),
            'geometry_sha256':hashlib.sha256(canonical_bytes(scene)).hexdigest()}
    return {'recipe':canonical,'geometry':scene,'report':report}


def sem_guide_profile(preset):
    """Build a measured-size Dwivedi strip using the registered sidewall transfer."""
    names={"sem-470":(450.,470.),"sem-607":(600.,606.7),"sem-805":(800.,805.)}
    nominal,base=names[preset]
    height,step=211.,21.7
    top=base-step
    angle=math.degrees(math.atan(step/(2*height)))
    recipe=example_profile()
    recipe.update(rails=[{"center_um":0.,"mask_width_um":nominal/1000}],film_height_um=height/1000,
                  etch_depth_um=height/1000,sidewall_angle_deg=angle,side_bias_um=(top-nominal)/2000)
    # Malitson fused silica at 1.55 micrometres, matched with the published FEM check.
    wave2=1.55**2
    recipe["cladding_index"]=math.sqrt(1+sum(b*wave2/(wave2-c**2) for b,c in
                    [(0.6961663,0.0684043),(0.4079426,0.1162414),(0.8974794,9.896161)]))
    recipe["material"].update(name="Bulk silicon at 1550 nm",n=3.4757,k=0.,reference_wavelength_um=1.55,
                              source="https://doi.org/10.1063/1.555624",
                              notes="Li 293 K silicon index, treated as constant at the design wavelength.")
    record=dict(schema="isophotonix-sem-guide-v1",source="https://doi.org/10.1109/JLT.2015.2476603",
                source_location="Figure 6 (electron micrographs) and Table I",nominal_mask_nm=nominal,
                sem_bottom_width_nm=base,sem_height_nm=height,sem_height_halfwidth_nm=1.,
                sem_width_halfwidth_nm=4. if base in (470.,805.) else None,
                top_width_nm=top,top_width_source="SEM annotation" if base==606.7 else "middle-device sidewall transferred",
                model="Straight trapezoid in oxide. Independent measured phase and group-index errors are recorded in the dispersion study.")
    return recipe,record


def measured_die_corner(die):
    """Construct Xing et al. Table 4 die means for the nominal 450 nm fully etched silicon strip."""
    if die in ('sem-470','sem-607','sem-805'):
        return sem_guide_profile(die)
    samples = {'center':([0,0],469.34,211.58,1.26,.30),'edge':([-2,2],463.88,212.86,1.18,.42)}
    if die not in samples:
        raise ValueError('Choose a listed measured die or a published SEM guide.')
    location,width,height,sigma_width,sigma_height = samples[die]
    top_nm = width-2*height*math.tan(math.radians(5.))
    recipe = example_profile()
    recipe.update(rails=[{'center_um':0.,'mask_width_um':.450}],film_height_um=height/1000,
                  etch_depth_um=height/1000,sidewall_angle_deg=5.,side_bias_um=(top_nm-450)/2000,
                  cladding_index=1.44)
    recipe['material'].update(n=3.48,k=0.,reference_wavelength_um=1.55)
    record = dict(schema='isophotonix-extracted-die-mean-v1',die_xy=location,nominal_mask_nm=450.,
                  optically_extracted_mean_base_width_nm=width,optically_extracted_mean_height_nm=height,
                  within_die_std_width_nm=sigma_width,within_die_std_height_nm=sigma_height,
                  extraction_error_nm={'width':.37,'height':.26},sidewall_angle_from_wafer_plane_deg=85.,
                  derived_top_width_nm=top_nm,source='https://doi.org/10.1364/PRJ.6.001008',
                  source_location='Table 4, Sec. 6 and Fig. 2(a)',
                  scope='One oxide-clad process and mask width. Each corner preserves both means from the same die.')
    return recipe,record


def profile_project(value,*,target,resolution=24,duration_fs=35.,wavelength_um=1.55):
    if target!='meep/cpu':
        raise ValueError('The qualified finite etched-profile study requires explicit Meep CPU.')
    result=build_profile(value);r=result['recipe'];rail=result['report']['rails'][0]
    x=rail['center_um'];y=r['film_height_um']*.2;length=r['length_um']
    # These are declared point measurements, with actual source snapping recorded by the worker.
    cfg=LayoutStudy.model_validate(dict(geometry=result['geometry'],solver='meep',device='cpu',
        source_um={'x':x,'y':y,'z':-.3*length},field_probe_um={'x':x+min(.125,rail['top_width_um']/4),'y':y,'z':.225*length},
        wavelength_um=wavelength_um,resolution=resolution,duration_fs=duration_fs,pml_um=.5,cladding_index=r['cladding_index']))
    project=normalize_project(cfg.model_dump()).model_dump()
    from .layout_grid import rasterize
    import numpy as np
    estimate,_,dielectric=rasterize(cfg.model_dump())
    threshold=(r['material']['n']**2+r['cladding_index']**2)/2
    count=int(np.count_nonzero(dielectric>threshold))
    volume=count/resolution**3
    delta=(volume-result['report']['retained_volume_um3'])/result['report']['retained_volume_um3']
    result['report']['design_grid']={'resolution_per_um':resolution,'grid_xyz':estimate['grid'],'core_cells':count,
        'occupied_volume_um3':volume,'signed_relative_volume_error':delta,'within_eight_percent':abs(delta)<=.08,
        'definition':'Binary cell-centre design occupancy. The separate native Meep dielectric interpolates at boundaries.'}
    return {**result,'project':project,'estimate':estimate}


def recipe_from_import(imported,parameters):
    """Take an already-validated bare GDS import with one process layer and common straight longitudinal span."""
    stack=imported['process'];scene=imported['geometry'];report=imported['report']
    if len(stack['layers'])!=1 or len(scene['objects'])>24 or not scene['objects']:
        raise ValueError('Use one process layer with 1–24 disjoint, parallel, rectangular rails.')
    layer=stack['layers'][0];rails=[];span=None
    for obj in scene['objects']:
        if obj['kind']!='polygon' or obj['rotation_deg']!=0 or obj.get('holes') or len(obj['vertices'])!=4:
            raise ValueError('The mask must contain rectangular rails aligned with the GDS x axis.')
        hx,hy=obj['size']['x']/2,obj['size']['y']/2
        corners=[(v['x'],v['y']) for v in obj['vertices']]
        if not all(any(abs(a-x)<1e-9 and abs(b-y)<1e-9 for a,b in corners) for x in (-hx,hx) for y in (-hy,hy)):
            raise ValueError('Curved, angled, tapered and stepped-end masks need a longitudinal fabrication model.')
        ends=(obj['position']['x']-hx,obj['position']['x']+hx)
        if span and any(abs(u-v)>1e-9 for u,v in zip(ends,span)):
            raise ValueError('All protected strips must have the same physical longitudinal start and end.')
        span=ends;rails.append({'center_um':obj['position']['y'],'mask_width_um':2*hy})
    recipe={**parameters,'rails':rails,'length_um':span[1]-span[0],
        'film_height_um':layer['z_max_um']-layer['z_min_um'],'material':layer['material']}
    built=build_profile(recipe)
    digest=report.get('gds_sha256','')
    if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Provide the SHA-256 of the exact source GDS mask.')
    built['mask_provenance']={'gds_sha256':digest,'database_unit_um':report['precision_um'],
        'process_sha256':hashlib.sha256(canonical_bytes(stack)).hexdigest(),'top_cell':imported['hierarchy']['top_cell'],
        'layer':layer['layer'],'datatype':layer['datatype'],'mask_x_span_um':list(span),'original_film_z_span_um':[layer['z_min_um'],layer['z_max_um']],
        'coordinate_map':'GDS y → scene x; wafer film z minus its centre → scene y; GDS x minus the mask span centre → scene z.'}
    return built


class ProfileRequest(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid',allow_inf_nan=False)
    recipe:dict
    target:Literal['meep/cpu']
    resolution:int=Field(default=24,ge=10,le=40)
    duration_fs:float=Field(default=35.,ge=5,le=120)
    wavelength_um:float=Field(default=1.55,ge=.5,le=3.)
    gds_base64:str|None=Field(default=None,max_length=4*((MAX_GDS_BYTES+2)//3))
    process:dict|None=None
    top_cell:str|None=Field(default=None,max_length=32)


def prepare_profile(value):
    args=ProfileRequest.model_validate(value)
    recipe=args.recipe;lineage=None
    if (args.gds_base64 is None)!=(args.process is None) or (args.top_cell is not None and args.gds_base64 is None):
        raise ValueError('A GDS mask requires its explicit process stack. A top cell applies to a supplied mask.')
    if args.gds_base64 is not None:
        from .gds_worker import dispatch
        raw=base64.b64decode(args.gds_base64,validate=True)
        if not raw or len(raw)>MAX_GDS_BYTES:raise ValueError('Use a nonempty GDS mask of at most 4 MiB.')
        imported=dispatch('import',dict(gds_base64=args.gds_base64,process=args.process,top_cell=args.top_cell))
        imported['report']['gds_sha256']=hashlib.sha256(raw).hexdigest()
        fabricated=recipe_from_import(imported,recipe)
        recipe=fabricated['recipe'];lineage=fabricated['mask_provenance']
    result=profile_project(recipe,target=args.target,resolution=args.resolution,duration_fs=args.duration_fs,wavelength_um=args.wavelength_um)
    result['mask_provenance']=lineage
    return result


