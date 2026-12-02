"""Acquire matched straight-guide phase at multiple transverse grid registrations."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from scripts.curved_ring_coupler import acquire_config
from scripts.isolated_ring_bend_material import _strip
from scripts.ring_wall_tensor import in_plane_inverse

PROTOCOL = 'docs/verification/straight-registration-protocol.json'
VENDORS = ('lumerical', 'tidy3d', 'tidy3d-frozen')
MESHES = (20, 24)
FRACTIONS = (0., .25, .5)
WAVELENGTHS = (1.5483870967741937, 1.55)


def case_name(vendor, mesh, axis, fraction):
    return f'{vendor}-r{mesh}-{axis}-q{int(fraction*4)}'


def all_cases():
    return product(VENDORS, MESHES, ('x', 'y'), FRACTIONS)


def configuration(vendor, mesh, direction, fraction, duration_scale=1):
    if (vendor not in VENDORS or mesh not in MESHES or direction not in ('x', 'y')
            or fraction not in FRACTIONS or duration_scale not in (1, 2)):
        raise ValueError('Unregistered guide, mesh, direction, offset or duration.')
    ansys = vendor == 'lumerical'
    silicon, oxide = (3.4772318424714372, 1.4445618291988784) if vendor == 'tidy3d-frozen' else (3.48, 1.44)
    axis = ('x','y').index(direction)
    lengths = [4,4,4]
    lengths[axis] = 6
    shape = [length*mesh for length in lengths]
    origin = [-length/2 for length in lengths]
    geometry = dict(vendor=vendor, resolution=mesh, axis=axis, shape=shape, origin_um=origin,
                    width_um=.4 if ansys else .43, height_um=.18 if ansys else .22,
                    radius_um=3.1 if ansys else 5., transverse_offset_cells=fraction,
                    silicon_index=silicon, substrate_index=oxide, top_index=1. if ansys else oxide,
                    aperture_um=2., pml_um=.75)
    launch = 'bus' if axis==0 else 'leg'
    ports = []
    for name, longitudinal in zip((launch+'_left','middle','output'),(-1.,0.,1.)):
        target = [0.,0.,0.]
        target[axis] = longitudinal
        size = [2*mesh]*3
        size[axis] = 1
        start = [round((x-lo)*mesh)-n//2 for x,lo,n in zip(target,origin,size)]
        ports.append(dict(name=name, axis=axis, inward_sign=1, target_um=target, native_um=target,
                          start=start, size=size))
    return dict(study='straight-registration', geometry=geometry, ports=ports, launch=launch,
                role=launch+'-reference', duration_um_c=120.*duration_scale,
                basis_um=WAVELENGTHS, wavelength_um=WAVELENGTHS)


def straight_inverse(g, role):
    """Exact lateral and vertical strip fractions sampled at each electric Yee location."""
    mesh, axis = g['resolution'], g['axis']
    if role != ('bus-reference','leg-reference')[axis]:
        raise ValueError('Guide and acquisition directions disagree.')
    dx = 1/mesh
    transverse = 1-axis
    shape = tuple(g['shape'])
    lateral = g['origin_um'][transverse]+np.arange(shape[transverse])*dx
    vertical = g['origin_um'][2]+np.arange(shape[2])*dx
    si, sub, top = (g[k]**2 for k in ('silicon_index','substrate_index','top_index'))
    inv = np.zeros((9,*shape), np.float32)
    for c in range(3):
        t = lateral + (.5*dx if c==transverse else 0.)
        z = vertical + (.5*dx if c==2 else 0.)
        fill = _strip(t,g['transverse_offset_cells']*dx,g['width_um'],dx)[:,None]
        h = g['height_um']/2
        depth = np.clip((np.minimum(z+dx/2,h)-np.maximum(z-dx/2,-h))/dx,0.,1.)
        below = np.clip((-h-(z-dx/2))/dx,0.,1.)
        if c==2:
            inside = 1/(below/sub + depth/si + (1-below-depth)/top)
            outside = 1/(below/sub + (1-below)/top)
            section = 1/(fill*inside + (1-fill)*outside)
        else:
            xx,_,yy = in_plane_inverse(fill,float(transverse==0),float(transverse==1),
                                       depth,below,si,sub,top)
            section = xx if c==0 else yy
        inv[4*c] = np.expand_dims(section,axis=axis)
    return inv


def run_case(vendor, mesh, axis, fraction, output, duration_scale=1):
    config = configuration(vendor, mesh, axis, fraction, duration_scale)
    return acquire_config(config, case_name(vendor,mesh,axis,fraction), output, straight_inverse,
                          extra_sources=(PROTOCOL,'scripts/straight_registration.py'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vendor',choices=VENDORS,required=True)
    parser.add_argument('--mesh',choices=MESHES,type=int,required=True)
    parser.add_argument('--axis',choices=('x','y'),required=True)
    parser.add_argument('--offset-cells',choices=FRACTIONS,type=float,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--duration-scale',type=int,choices=(1,2),default=1)
    args=parser.parse_args()
    record=run_case(args.vendor,args.mesh,args.axis,args.offset_cells,args.output,args.duration_scale)
    print(record['config']['geometry']['vendor'], record['device_name'], record['performance']['steps'],
          'steps;', record['performance']['cuda_event_elapsed_seconds'], 'CUDA-event s', flush=True)
