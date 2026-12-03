"""Open symmetric slab dispersion and physical geometry used by the native MPB worker."""
import math
import numpy as np

TAIL_LIMIT=.003

def physical(scene,cfg):
    solids=scene['objects']
    if scene.get('connections') or len(solids)!=1 or solids[0]['id']!=cfg.core_object_id:
        raise ValueError('A slab-mode study requires exactly one bound core with no circuit connections.')
    obj=solids[0];domain=scene['domain']
    if (obj['kind']!='box' or abs(obj['rotation_deg'])>1e-9 or any(abs(v)>1e-9 for v in obj['position'].values())
        or any(abs(obj['size'][axis]-domain[axis])>1e-9 for axis in ('x','z'))):
        raise ValueError('The centered slab box must span the complete x and z extents. Its thickness is Size Y.')
    n=obj['refractive_index']
    if 'material_id' in obj:
        material=next(m for m in scene['materials'] if m['id']==obj['material_id'])
        if material['model']!='constant-nk' or material['k']!=0:raise ValueError('Slab modes require a lossless constant scalar index.')
        n=material['n']
    d=obj['size']['y'];span=domain['y'];cells=math.ceil(span*cfg.resolution)
    if not cfg.cladding_index<n<=8:raise ValueError('The slab core must have higher index than its cladding.')
    if d>=span or d*cfg.resolution<6:raise ValueError('Keep finite cladding on either side and resolve the slab thickness with at least six grid cells.')
    if cells>4096 or cells*cfg.mode_count*len(cfg.wavelength_um)>110000:raise ValueError('The native mode field grid exceeds the bounded sample budget.')
    return dict(core_index=n,cladding_index=cfg.cladding_index,thickness_um=d,span_um=span,grid_cells=cells)


def dispersion(wave,order,n,nc,d,pol):
    """Bracket each parity interval of the open-slab dispersion relation."""
    v=math.pi*d*math.sqrt(n*n-nc*nc)/wave
    low=order*math.pi/2
    if v<=low+1e-12*max(1.,v):
        return None
    lo,hi=low,min(v,low+math.pi/2)
    ratio=n*n/(nc*nc) if pol=='TM' else 1.
    for _ in range(80):
        u=(lo+hi)/2;w=math.sqrt(max(0.,(v-u)*(v+u)))
        if u-low-math.atan2(ratio*w,u)<0:lo=u
        else:hi=u
    u=(lo+hi)/2
    h=2*u/d;alpha=2*math.sqrt(max(0.,(v-u)*(v+u)))/d
    return math.hypot(nc,alpha*wave/(2*math.pi)),h,alpha


def profile(y,order,d,h,alpha):
    trig=np.sin if order%2 else np.cos
    sign=np.sign(y) if order%2 else np.ones_like(y)
    return np.where(abs(y)<=d/2,trig(h*y),sign*trig(h*d/2)*np.exp(-alpha*(abs(y)-d/2)))


def analytic_group(wave,order,n,nc,d,pol):
    eps=1e-5*wave
    mid=dispersion(wave,order,n,nc,d,pol);lo=dispersion(wave-eps,order,n,nc,d,pol);hi=dispersion(wave+eps,order,n,nc,d,pol)
    return mid[0]-wave*(hi[0]-lo[0])/(2*eps) if mid and lo and hi else None
