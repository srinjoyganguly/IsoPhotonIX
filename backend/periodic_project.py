"""Bind the one-period TE model to physical boxes in the common scene editor."""
import math
from typing import Literal

from pydantic import Field

from .periodic import PeriodicTE, _Strict, example_periodic, example_blazed


class PeriodicSettings(_Strict):
    schema_version: Literal[9] = 9
    study_type: Literal['periodic-te','periodic-tm'] = 'periodic-te'
    solver: Literal['fourier-modal'] = 'fourier-modal'
    device: Literal['cpu','gpu']
    top_index: float = Field(ge=1, le=8)
    bottom_index: float = Field(ge=1, le=8)
    background_index: float = Field(ge=1, le=8)
    incidence_deg: float = Field(default=0,ge=-80,le=80)
    wavelength_um: list[float] = Field(min_length=1,max_length=65)
    half_orders: int = Field(ge=1,le=63)
    field_wavelength_index: int | None = Field(default=None,ge=0)


def compile_periodic(scene, settings):
    """Physical, non-overlapping horizontal layers; the z-high exterior is the illuminated side."""
    period = scene['domain']['x']
    solids = sorted(scene['objects'], key=lambda v:-v['position']['z'])
    materials = {m['id']:m for m in scene.get('materials',[])}
    layers=[]
    bottom=None
    for solid in solids:
        size, pos=solid['size'],solid['position']
        if solid['kind'] != 'box' or abs(solid['rotation_deg']) > 1e-9:
            raise ValueError('The periodic diffraction solver requires axis-aligned rectangular bars or uniform films.')
        if not math.isclose(size['y'],scene['domain']['y'],abs_tol=1e-9,rel_tol=0) or abs(pos['y'])>1e-9:
            raise ValueError('Each bar must span the full invariant y extent.')
        if 'material_id' in solid:
            mat=materials[solid['material_id']]
            if mat['model']!='constant-nk' or mat['k']!=0:
                raise ValueError('Periodic diffraction currently requires lossless, wavelength-independent indices.')
        top=pos['z']+size['z']/2
        if bottom is not None:
            gap=bottom-top
            if gap < -1e-9:
                raise ValueError('Periodic solids overlap in z. Each horizontal layer permits one rectangular bar.')
            if gap>1e-9:
                layers.append(dict(thickness_um=gap,ridge_index=settings.background_index,
                                   groove_index=settings.background_index,fill=1.,centre_fraction=0.))
        bottom=pos['z']-size['z']/2
        layers.append(dict(thickness_um=size['z'],ridge_index=solid['refractive_index'],groove_index=settings.background_index,
                           fill=min(size['x']/period,1.),centre_fraction=pos['x']/period))
    if not layers:
        raise ValueError('Add at least one rectangular bar spanning the y extent of the periodic cell.')
    return PeriodicTE(**settings.model_dump(exclude={'background_index'}),period_um=period,layers=layers)


def project_from_config(config):
    """Represent a rectangular stack using the shared editable dielectric geometry."""
    spec=PeriodicTE.model_validate(config)
    patterned=[l.groove_index for l in spec.layers if 0<l.fill<1 and l.ridge_index!=l.groove_index]
    background=patterned[0] if patterned else spec.top_index
    if any(n!=background for n in patterned):
        raise ValueError('Editable periodic projects currently use one shared groove medium.')
    total=sum(l.thickness_um for l in spec.layers)
    z=total/2
    solids=[]
    for j,layer in enumerate(spec.layers):
        uniform=layer.fill in (0.,1.) or layer.ridge_index==layer.groove_index
        n=layer.groove_index if layer.fill==0. else layer.ridge_index
        fractional=0. if uniform else layer.centre_fraction
        width=spec.period_um*(1. if uniform else layer.fill)
        if abs(fractional)*spec.period_um+width/2 > spec.period_um/2+1e-9:
            raise ValueError('A bar crossing the periodic display seam cannot be opened as one editable box.')
        solids.append(dict(id=f'layer-{j+1}',name=('Uniform film' if uniform else 'Periodic bar')+f' {j+1}',
            kind='box',visible=True,rotation_deg=0.,radius=.1,inner_radius=.05,refractive_index=n,
            position=dict(x=fractional*spec.period_um,y=0.,z=z-layer.thickness_um/2),
            size=dict(x=width,y=1.,z=layer.thickness_um)))
        z-=layer.thickness_um
    geometry=dict(schema='isophotonix-geometry',schema_version=2,name='Multilevel blazed diffraction cell' if spec.study_type=='periodic-tm' and spec.layers==example_blazed().layers and spec.period_um==1.866 else 'Periodic diffraction cell',
        units='um',mode='draft-3d',domain=dict(x=spec.period_um,y=1.,z=max(2.,total+.2)),
        objects=solids,components=[],materials=[])
    settings=spec.model_dump(exclude={'layers','period_um'})
    settings['background_index']=background
    return geometry,{'id':'diffraction-1','name':f'Periodic {spec.study_type[-2:].upper()} diffraction','settings':settings}


def example_periodic_project(polarization='te'):
    from .project import normalize_project
    examples={'te':example_periodic,'tm':example_blazed}
    if polarization not in examples:
        raise ValueError('Choose TE or TM polarization.')
    return normalize_project(examples[polarization]().model_dump())
