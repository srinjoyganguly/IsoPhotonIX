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


def periodic_layers(scene, background_index):
    """Physical, non-overlapping horizontal layers; the z-high exterior is the illuminated side."""
    period = scene['domain']['x']
    solids = sorted(scene['objects'], key=lambda v:-v['position']['z'])
    materials = {m['id']:m for m in scene.get('materials',[])}
    slices=[]
    for solid in solids:
        size,pos=solid['size'],solid['position']
        if solid['kind']!='box' or abs(solid['rotation_deg'])>1e-9:
            raise ValueError('Each periodic layer requires axis-aligned bars or a uniform film.')
        if abs(size['y']-scene['domain']['y'])>1e-9 or abs(pos['y'])>1e-9:
            raise ValueError('Each bar must span the full invariant y extent.')
        if 'material_id' in solid:
            mat=materials[solid['material_id']]
            if mat['model']!='constant-nk' or mat['k']!=0:
                raise ValueError('Periodic diffraction requires lossless, wavelength-independent indices.')
        top,bottom=pos['z']+size['z']/2,pos['z']-size['z']/2
        interval=(pos['x']-size['x']/2,pos['x']+size['x']/2,solid['refractive_index'])
        if slices and abs(top-slices[-1][0])<=1e-10 and abs(bottom-slices[-1][1])<=1e-10:
            slices[-1][2].append(interval)
        else:
            slices.append((top,bottom,[interval]))
    layers=[]
    previous_bottom=None
    for top,bottom,segments in slices:
        if previous_bottom is not None:
            gap=previous_bottom-top
            if gap < -1e-9:
                raise ValueError('Periodic bars overlap in depth without sharing a complete layer.')
            if gap>1e-9:
                layers.append(dict(thickness_um=gap,ridge_index=background_index,
                                   groove_index=background_index,fill=1.,centre_fraction=0.))
        previous_bottom=bottom
        intervals=sorted(segments)
        start,stop,index=intervals[0]
        for left,right,material in intervals[1:]:
            if material!=index:
                raise ValueError('A horizontal layer supports one ridge index and one groove index.')
            if left<stop-1e-10:
                raise ValueError('Periodic bars overlap within a horizontal layer.')
            if abs(left-stop)<=1e-10:
                stop=right
            elif len(intervals)==2 and abs(start+period/2)<=1e-10 and abs(right-period/2)<=1e-10:
                # Two displayed pieces form one bar through the periodic seam.
                start,stop=left,stop+period
            else:
                raise ValueError('Disconnected internal bars require a multi-ridge Fourier material model.')
        width=stop-start
        centre=((start+stop)/(2*period)+.5)%1-.5
        layers.append(dict(thickness_um=top-bottom,ridge_index=index,groove_index=background_index,
                           fill=min(width/period,1.),centre_fraction=0. if abs(width-period)<=1e-12 else centre))
    if not layers:
        raise ValueError('Add at least one rectangular bar spanning the y extent of the periodic cell.')
    return period,layers


def compile_periodic(scene, settings):
    period,layers=periodic_layers(scene,settings.background_index)
    return PeriodicTE(**settings.model_dump(exclude={'background_index'}),period_um=period,layers=layers)


def matches_historical_box_stack(scene, settings, current, recorded):
    """Verify the exact pre-seam v9 box compiler (9757907) for an existing completed run.

    The caller has already applied the current geometry and material admission.
    Only the original finite stack with one unrotated box per horizontal band qualifies.
    """
    outside_layers={key:value for key,value in current.items() if key!='layers'}
    if outside_layers!={key:value for key,value in recorded.items() if key!='layers'}:
        return False
    period=current['period_um']
    background=settings.background_index
    layers=[]
    bottom=None
    for solid in sorted(scene['objects'],key=lambda s:-s['position']['z']):
        size,pos=solid['size'],solid['position']
        top=pos['z']+size['z']/2
        if bottom is not None:
            gap=bottom-top
            if gap < -1e-9:
                return False
            if gap > 1e-9:
                layers.append(dict(thickness_um=gap,ridge_index=background,groove_index=background,
                                   fill=1.,centre_fraction=0.))
        bottom=pos['z']-size['z']/2
        layers.append(dict(thickness_um=size['z'],ridge_index=solid['refractive_index'],groove_index=background,
                           fill=min(size['x']/period,1.),centre_fraction=pos['x']/period))
    return layers==recorded['layers']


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
        name=('Uniform film' if uniform else 'Periodic bar')+f' {j+1}'
        centre=fractional*spec.period_um
        left,right=centre-width/2,centre+width/2
        half=spec.period_um/2
        intervals=[(left,right)]
        if left < -half-1e-12:
            intervals=[(-half,right),(left+spec.period_um,half)]
        elif right > half+1e-12:
            intervals=[(left,half),(-half,right-spec.period_um)]
        for i,(start,stop) in enumerate(intervals):
            if stop-start<.001-1e-12:
                raise ValueError('A displayed periodic fragment is smaller than the 1 nm editable geometry limit. Adjust the slice count or bar registration.')
            suffix=f'-part-{i+1}' if len(intervals)>1 else ''
            solids.append(dict(id=f'layer-{j+1}'+suffix,name=name+suffix,kind='box',visible=True,
                rotation_deg=0.,radius=.1,inner_radius=.05,refractive_index=n,
                position=dict(x=(start+stop)/2,y=0.,z=z-layer.thickness_um/2),
                size=dict(x=stop-start,y=1.,z=layer.thickness_um)))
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


def published_tooth_project(device="cpu"):
    """Editable TE cross-section of the 620 nm straight coupler unit cell."""
    from .project import normalize_project
    spec = PeriodicTE(
        period_um=.62, top_index=1., bottom_index=3.47, incidence_deg=14.5, device=device,
        wavelength_um=[(1500 + 2.5*i)/1000 for i in range(41)], half_orders=25, field_wavelength_index=20,
        layers=[
            dict(thickness_um=.42, ridge_index=1.44, groove_index=1.44, fill=1.),
            dict(thickness_um=.16, ridge_index=3.47, groove_index=1.44, fill=.8),
            dict(thickness_um=.10, ridge_index=3.47, groove_index=3.47, fill=1.),
            dict(thickness_um=2., ridge_index=1.44, groove_index=1.44, fill=1.),
        ],
    )
    project = normalize_project(spec.model_dump())
    data = project.model_dump()
    data['name'] = 'Straight grating tooth unit cell'
    data['studies'][0]['name'] = 'TE tooth diffraction at 14.5 degrees'
    names = ('Top oxide', 'Patterned silicon tooth', 'Residual silicon film', 'Buried oxide')
    for obj, name in zip(data['geometry']['objects'], names, strict=True):
        obj['name'] = name
    return normalize_project(data)
