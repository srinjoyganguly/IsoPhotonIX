"""Admission and source-independent physical model for an invariant-z planar circuit."""
import math
from .geometry_draft import geometry_bounds


def index_of(obj,materials):
    m=materials.get(obj.get('material_id'))
    if m is None:return obj['refractive_index']
    if m['model']!='constant-nk' or m['k']!=0:
        raise ValueError('Planar BeamZ propagation supports lossless, nondispersive, scalar dielectrics.')
    return m['n']


def physical(cfg):
    g=cfg['geometry'];domain=g['domain'];objects=g['objects'];r=cfg['resolution'];c=cfg['cladding_index']
    if g['mode']!='draft-3d' or not 1<=len(objects)<=64:raise ValueError('Select 1 to 64 physical solids.')
    L,H=domain['x'],domain['y'];nx,ny=round(L*r),round(H*r)
    if max(abs(nx-L*r),abs(ny-H*r))>1e-7:raise ValueError('Choose a resolution that gives integral x and y domain cell counts.')
    if nx*ny>220000 or max(nx,ny)>1000:raise ValueError('This planar run exceeds its supported transverse grid size.')
    m={a['id']:a for a in g.get('materials',[])};d={o['id']:o for o in objects};p=cfg['pml_um'];dx=1/r
    if p*r<8:raise ValueError('Resolve the absorbing layer with at least eight cells.')
    ports=[]
    for key,face in [('input_core_object_id',-L/2),('output_core_object_id',L/2)]:
        obj=d.get(cfg[key])
        if obj is None or obj['kind']!='box' or abs(obj['rotation_deg'])>1e-9:
            raise ValueError('Bind an unrotated rectangular strip at both input and output.')
        b=geometry_bounds(obj)
        if abs(b['min' if face<0 else 'max']['x']-face)>1e-8:raise ValueError('Each terminal strip must reach its outer x domain face through the absorber.')
        ports.append((obj,b))
    left,right=ports
    n=index_of(left[0],m);width=left[0]['size']['y'];y=left[0]['position']['y']
    if abs(right[0]['size']['y']-width)>1e-8 or abs(index_of(right[0],m)-n)>1e-8 or abs(right[0]['position']['y']-y)>1e-8 or n<=c:
        raise ValueError('Both terminals require identical core index, width and centered propagation axis, with lower cladding index.')
    if width*r<6:raise ValueError('Resolve the terminal width with at least six cells.')
    src,x1,x2=(cfg[k] for k in ('source_x_um','input_plane_x_um','output_plane_x_um'))
    aperture=cfg['aperture_um']
    if min(src+L/2-p,x1-src,x2-x1,L/2-x2-p)<3*dx-1e-9:
        raise ValueError('Leave at least three cells between the CPML interior edge, source, ordered ports and right absorber.')
    if aperture<width+6*dx or abs(y)+aperture/2>H/2-p+1e-9:raise ValueError('Both modal apertures must contain the guide and fit outside the lateral absorbers.')
    def aligned(x):
        return abs(x-round(x))<1e-7
    if not all(aligned((x+L/2)*r) for x in (src,x1,x2)) or not all(aligned((y+H/2+s*aperture/2)*r) for s in (-1,1)):
        raise ValueError('Choose physical source, port planes and lateral aperture edges at grid nodes on the selected mesh.')
    if left[1]['max']['x']<x1+2*dx-1e-8 or right[1]['min']['x']>x2-2*dx+1e-8:
        raise ValueError('Each terminal strip must cover the two-cell interior guard at its measurement plane.')
    if left[0]['id']!=right[0]['id'] and left[1]['max']['x']>right[1]['min']['x']+1e-8:
        raise ValueError('The two bound terminal boxes must not overlap each other.')
    indices=[]
    for obj in objects:
        b=geometry_bounds(obj);index=index_of(obj,m);indices.append(index)
        if abs(obj['position']['z'])>1e-8 or abs(obj['size']['z']-domain['z'])>1e-8:raise ValueError('Every planar solid must span the entire design z extent and be centered on z=0.')
        if any(b['min'][a]<-domain[a]/2-1e-8 or b['max'][a]>domain[a]/2+1e-8 for a in ('x','y')):raise ValueError('A planar solid extends outside the design domain.')
        if obj['id'] not in (left[0]['id'],right[0]['id']):
            if b['min']['x']<x1+2*dx-1e-8 or b['max']['x']>x2-2*dx+1e-8 or max(-b['min']['y'],b['max']['y'])>H/2-p:
                raise ValueError('Additional device features must be between both guarded ports and outside the lateral absorber.')
    if min(cfg['wavelength_um'])*r/max(indices+[c])<8:raise ValueError('Resolve the shortest material wavelength with at least eight cells.')
    dt_fs=.8*dx/(.299792458*math.sqrt(2));steps=math.ceil(cfg['duration_fs']/dt_fs)
    if steps*nx*ny>2400000000:raise ValueError('The planar evolution exceeds its bounded cell-update budget.')
    return dict(width_um=width,core_index=n,cladding_index=c,axis_y_um=y,domain_xy_um=[L,H],grid_xy=[nx,ny],
                cells=nx*ny,dx_um=dx,nominal_dt_fs=dt_fs,steps=steps,stage_count=2,
                planes_x_um=[x1,x2],source_x_um=src,aperture_um=aperture,
                planning_memory_mib=400+math.ceil(nx*ny*1800/2**20))
