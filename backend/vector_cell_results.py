"""Read and reconcile native transmitted field planes and zero-order Jones matrices."""
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from .archive_io import open_artifact
from .vector_periodic_cell import measure, physical_spec


def acquire(config,output):
    import meep
    spec=physical_spec(config['geometry'],config['post_id'],config['wavelength_um'],config['resolution'])
    planes={}
    report=measure(spec,planes)
    for key in ('t','r'):
        pairs=np.asarray(report[key])
        planes[key]=pairs[...,0]+1j*pairs[...,1]
    output=Path(output)
    np.savez_compressed(output/'arrays.npz',**planes)
    return dict(solver='meep',actual_device='CPU',device_name='CPU',dimensions=3,
                field_shape=list(planes['transmitted_e_x'].shape),field_units='Electric field / empty incident field',
                versions={'meep':meep.__version__,'numpy':np.__version__,'python':platform.python_version()},
                total_seconds=report['elapsed_s'],result=report,arrays_sha256=hashlib.sha256((output/'arrays.npz').read_bytes()).hexdigest())


def read_arrays(directory,metadata=None):
    root=Path(directory)
    if metadata is None:
        with open_artifact(root/'metadata.json') as stream:metadata=json.load(stream)
    with open_artifact(root/'arrays.npz') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=metadata['arrays_sha256']:
            raise ValueError('Vector-cell archive differs from its native receipt.')
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as record:a={k:record[k] for k in record.files}
    expected={'x_um','y_um','weights','transmitted_e_x','transmitted_e_y','t','r'}
    if set(a)!=expected or any(not np.isfinite(v).all() for v in a.values()):
        raise ValueError('Unexpected or non-finite native polarization data.')
    for coordinate in (a['x_um'],a['y_um']):
        if (coordinate.ndim!=1 or coordinate.size<2 or np.iscomplexobj(coordinate)
                or np.any(np.diff(coordinate)<=0)):
            raise ValueError('Invalid native transverse coordinates.')
    shape=(len(a['x_um']),len(a['y_um']))
    weights=a['weights']
    if (weights.shape!=shape or np.iscomplexobj(weights) or np.any(weights<0)
            or not weights.sum()>0):
        raise ValueError('Invalid native quadrature weights.')
    for j,k in enumerate(('transmitted_e_x','transmitted_e_y')):
        if a[k].shape!=(2,*shape) or a['t'].shape!=(2,2) or a['r'].shape!=(2,2):
            raise ValueError('Invalid vector cell array dimensions.')
        projected=(a[k]*a['weights']).sum(axis=(1,2))/a['weights'].sum()
        if not np.allclose(a['t'][:,j],projected,rtol=1e-9,atol=1e-12):
            raise ValueError('A full-plane field integral disagrees with the stored transmission matrix.')
    for k in ('t','r'):
        reim=np.asarray(metadata['result'][k])
        if reim.shape!=(2,2,2) or not np.array_equal(a[k],reim[...,0]+1j*reim[...,1]):
            raise ValueError('Native complex coefficients differ from the annotated result.')
    return a


def response(directory,polarization='x',component='y'):
    if polarization not in ('x','y') or component not in ('x','y'):
        raise ValueError('Choose x or y for the source and received field.')
    with open_artifact(Path(directory)/'metadata.json') as f:metadata=json.load(f)
    a=read_arrays(directory,metadata)
    field=a['transmitted_e_'+polarization]['xy'.index(component)]
    return dict(measurement=metadata['result'],source=polarization,component=component,
                x_um=a['x_um'].tolist(),y_um=a['y_um'].tolist(),magnitude=np.abs(field).T.tolist(),
                phase_rad=np.angle(field).T.tolist(),field_unit='electric amplitude relative to the reference')
