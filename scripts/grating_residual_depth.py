"""Isolate vertical material sampling only in the 100 nm residual Tidy3D film."""
import numpy as np


def apply(model, axes, staggered):
    """Change the etched-film columns without editing the source, taper or tooth rule."""
    if model['geometry'] != 'tidy3d' or not model['residual_slab_laterally_extended']:
        raise ValueError('The registered depth-only control requires the extended straight-grating film.')
    xs, ys, zs = axes
    dx = 1/model['resolution']
    height = model['height']-model['etch']
    si, oxide = model['n_si']**2, model['n_oxide']**2

    def fraction(coordinates, low, high):
        return np.clip((np.minimum(coordinates+dx/2,high)-np.maximum(coordinates-dx/2,low))/dx,0.,1.)

    def midpoint(array,axis):
        indices=np.maximum(0,np.arange(array.shape[axis])-1)
        return .5*(array+np.take(array,indices,axis=axis))

    # Match the original cell-centered lateral coverage and the worker's averaging
    # at each electric component. The fraction includes only residual-film columns.
    teeth=np.zeros_like(xs)
    for tooth in range(model['teeth']):
        left=tooth*model['period']
        teeth+=fraction(xs,left,left+model['period']*model['fill'])
    width=fraction(ys,-model['width']/2,model['width']/2)
    film_only=np.clip(fraction(xs,0.,np.inf)[:,None]-teeth[:,None]*width,0.,1.)
    # Snap roundoff at exact full-tooth/film boundaries to their geometric limits.
    film_only[film_only<1e-12]=0.
    film_only[film_only>1-1e-12]=1.
    old_z=fraction(zs,0.,height)
    for component in range(3):
        lateral=film_only
        if component!=0:
            lateral=midpoint(lateral,0)
        if component!=1:
            lateral=midpoint(lateral,1)
        if component==2:
            old_epsilon=oxide+(si-oxide)*old_z
            new_epsilon=1/(old_z/si+(1-old_z)/oxide)
        else:
            old_epsilon=oxide+(si-oxide)*midpoint(old_z,0)
            new_epsilon=oxide+(si-oxide)*fraction(zs-dx/2,0.,height)
        delta=new_epsilon-old_epsilon
        for k in np.flatnonzero(abs(delta)>1e-12):
            staggered[component,:,:,k]+=lateral*delta[k]
    return staggered
