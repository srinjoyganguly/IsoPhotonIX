"""Sampling and physical admission for a scalar homogeneous optical bench, using µm."""
import math

SCHEME='scalar-angular-spectrum'
PLAN='angular-spectrum'
LIMITS={'maximum_unresolved_spectral_fraction':.01,'maximum_near_nyquist_spectral_fraction':.015,
        'maximum_padded_edge_intensity_fraction':.01,'maximum_source_edge_intensity_fraction':.005,
        'minimum_cropped_fraction_for_beam_moments':.99,'phase_relative_intensity_floor':1e-8}


def physical(cfg):
    g=cfg['geometry'];d=g['domain']
    if (cfg.get('schema_version'),cfg.get('study_type'),cfg.get('solver'))!=(13,SCHEME,PLAN) or cfg.get('device') not in ('cpu','gpu'):
        raise ValueError('Choose an explicit supported scalar angular-spectrum target.')
    if g.get('mode')!='draft-3d' or any(g.get(k) for k in ('objects','components','connections')):
        raise ValueError('Use an empty homogeneous bench. Finite dielectric solids and connected layouts require a field solver.')
    nx,ny,pad=(cfg[k] for k in ('points_x','points_y','padding_factor'))
    if any(type(v)!=int or not 32<=v<=512 or v%2 for v in (nx,ny)) or type(pad)!=int or not 1<=pad<=4:
        raise ValueError('Use even transverse sample counts between 32 and 512 and integer padding 1–4.')
    if nx*ny*pad**2>2_359_296:raise ValueError('Padded scalar grid exceeds 2,359,296 complex samples.')
    def bounded(key,lo,hi,optional=False):
        v=cfg[key]
        if optional and v is None:return v
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not lo<=v<=hi:
            raise ValueError(f'{key} is outside its supported physical range.')
        return v
    wave=bounded('wavelength_um',.35,3.);n=bounded('medium_index',1.,4.)
    for key in 'xyz':
        if not isinstance(d[key],(float,int)) or not math.isfinite(d[key]) or not .1<=d[key]<=1000:
            raise ValueError('Invalid homogeneous optical bench size.')
    dx,dy=d['x']/nx,d['y']/ny
    waist=bounded('waist_um',.05,500,True);width=bounded('aperture_width_um',.05,1000,True)
    height=bounded('aperture_height_um',.05,1000,True);focal=bounded('focal_length_um',.1,10000,True)
    if cfg['source_type'] not in ('gaussian','uniform') or (cfg['source_type']=='gaussian')!=(waist is not None):
        raise ValueError('Gaussian illumination requires a waist; uniform illumination has none.')
    if waist is not None and waist<4*max(dx,dy):
        raise ValueError('Resolve the Gaussian 1/e field radius with at least four samples on both axes.')
    aperture=cfg['aperture']
    if aperture=='none':
        if width is not None or height is not None or waist is None:
            raise ValueError('A finite uniform launch needs a physical aperture; an open Gaussian has no aperture dimensions.')
    elif aperture in ('circle','slit'):
        if width is None or (aperture=='slit')!=(height is not None):
            raise ValueError('A circular pupil requires a diameter; a finite slit requires width and height.')
        aperture_y=height if height is not None else width
        if width> d['x']-2*dx or aperture_y>d['y']-2*dy:
            raise ValueError('Keep the entire aperture one sample inside the launch window on every side.')
        if width<4*dx or aperture_y<4*dy:
            raise ValueError('Resolve every finite aperture dimension with at least four samples.')
    else:raise ValueError('Choose an open, circular or finite slit pupil.')
    if focal is not None:
        # Quadratic phases can fold onto a low spatial frequency when sampled too coarsely.
        # Limit the illuminated region to the same relative intensity floor used for phase.
        gaussian_radius=waist*math.sqrt(-.5*math.log(LIMITS['phase_relative_intensity_floor'])) if waist else math.inf
        extent_x=min(d['x']/2, gaussian_radius, width/2 if width is not None else math.inf)
        extent_y=min(d['y']/2, gaussian_radius, (height or width)/2 if width is not None else math.inf)
        if 2*n*max(dx*extent_x,dy*extent_y)>=wave*focal:
            raise ValueError('The quadratic lens phase exceeds transverse Nyquist within the illuminated pupil. Increase samples or focal length.')
    planes=cfg['distances_um']
    if (not isinstance(planes,list) or not 2<=len(planes)<=12 or planes[0]!=0 or
        any(type(v) not in (int,float) or not math.isfinite(v) or v<0 or v>d['z'] for v in planes) or planes!=sorted(set(planes))):
        raise ValueError('List the input at zero and 1–11 strictly increasing physical distances within the bench z span.')
    if nx*ny*len(planes)>2_400_000:raise ValueError('Stored complex output exceeds 2.4 million samples.')
    from .pupil_aberration import admit
    admit(cfg,dx,dy)
    spec={'work_type':'angular-spectrum','grid_xy':[nx,ny],'padded_grid_xy':[nx*pad,ny*pad],
            'pitch_xy_um':[dx,dy],'window_xy_um':[d['x'],d['y']],'source_plane_z_um':-d['z']/2,
            'planes':len(planes),'cells':nx*ny*pad**2,'fft_count':1+len(planes)-1,
            'planning_memory_mib':max(8,math.ceil((nx*ny*pad**2*200+nx*ny*len(planes)*40)/2**20)),
            'planning_disk_mib':max(4,math.ceil(nx*ny*len(planes)*25/2**20)),
            'medium_wavelength_um':wave/n,'paraxial_lens':focal is not None,'limits':dict(LIMITS)}
    if cfg.get('aberration') is not None:
        if nx*ny*(len(planes)+1)>2_400_000:raise ValueError('Stored fields including the matched ideal pupil exceed 2.4 million samples.')
        spec['fft_count']+=2
        spec['planning_memory_mib']+=math.ceil(nx*ny*(len(planes)*17+80)/2**20)
        spec['planning_disk_mib']+=math.ceil(nx*ny*24/2**20)
    return spec
