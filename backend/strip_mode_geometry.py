"""Physical admission for a single x-invariant, centered, lossless rectangular strip."""
import math

from .geometry_draft import validate_geometry


def strip_spec(config):
    g=validate_geometry(config['geometry'])
    if g['mode']!='draft-3d' or len(g['objects'])!=1:
        raise ValueError('Select a 3D draft with one rectangular strip in uniform cladding.')
    o=g['objects'][0]
    if (o['id']!=config['core_object_id'] or o['kind']!='box' or o['rotation_deg']%180!=0
            or o['position']['y']!=0 or o['position']['z']!=0):
        raise ValueError('The strip requires one unrotated rectangular core centered in y and z.')
    mat=next((m for m in g.get('materials',[]) if m['id']==o.get('material_id')),None)
    if mat and (mat['model']!='constant-nk' or mat['k']!=0):
        raise ValueError('Select a real constant-index core for this transverse eigenmode study.')
    n=o['refractive_index'];clad=config['cladding_index'];wavelength=config['wavelength_um'];r=config['resolution']
    width,height=o['size']['y'],o['size']['z'];sy,sz=g['domain']['y'],g['domain']['z']
    if not 1<=clad<n<=8 or min(width,height)*r<4 or wavelength*r/n<8:
        raise ValueError('Use a guiding real index contrast, four cells across each core dimension and eight per material wavelength.')
    if min((sy-width)/2,(sz-height)/2)<max(.2,4/r):
        raise ValueError('Leave at least 0.2 µm and four mesh cells of cladding on each side of the strip.')
    ny,nz=math.ceil(sy*r),math.ceil(sz*r)
    if ny*nz>320_000:
        raise ValueError('The transverse grid exceeds 320,000 cells. Reduce the cladding span or resolution.')
    return dict(width_um=width,height_um=height,core_index=n,cladding_index=clad,span_y_um=sy,
                span_z_um=sz,wavelength_um=wavelength,resolution=r,family=config['family'],nominal_cells=ny*nz)
