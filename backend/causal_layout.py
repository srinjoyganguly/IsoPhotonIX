"""Patterned causal solid example and validated access to the physical point probe."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .geometry_draft import evaluate_material


def example_causal_layout():
    from .causal_film import example_film
    from .layout_study import LayoutStudy
    mat = deepcopy(example_film().geometry['materials'][0])
    mat.update(id='guide-lorentz',name='Synthetic guide oscillator')
    cylinder_mat = deepcopy(mat)
    cylinder_mat.update(id='inclusion-lorentz',name='Synthetic inclusion oscillator')
    cylinder_mat['poles'][0]['delta_epsilon'] = .35
    def xy(vertices):
        return [dict(x=x,y=y) for x,y in vertices]
    guide = dict(id='patterned-guide',name='Rotated finite guide with aperture',kind='polygon',
        material_id=mat['id'],refractive_index=evaluate_material(mat,1.55)['n'],visible=True,
        position=dict(x=0.,y=0.,z=0.),size=dict(x=2.16,y=.46,z=.32),radius=.5,inner_radius=0.,rotation_deg=12.,
        vertices=xy([(-1.08,-.23),(1.08,-.23),(1.08,.23),(-1.08,.23)]),
        holes=[xy([(-.17,.025),(-.17,.16),(.11,.16),(.11,.025)])])
    inclusion = dict(id='cylinder',name='Raised finite cylinder',kind='cylinder',visible=True,
        material_id=cylinder_mat['id'],refractive_index=evaluate_material(cylinder_mat,1.55)['n'],
        position=dict(x=.38,y=.41,z=.12),size=dict(x=.42,y=.42,z=.32),radius=.21,inner_radius=0.,rotation_deg=0.)
    geometry=dict(schema='isophotonix-geometry',schema_version=2,units='um',mode='draft-3d',
        name='Patterned finite passive Lorentz waveguide',domain=dict(x=4.2,y=3.2,z=2.4),
        objects=[guide,inclusion],components=[],materials=[mat,cylinder_mat])
    return LayoutStudy(geometry=geometry, wavelength_um=1.55,resolution=24,duration_fs=45.,pml_um=.5,
        source_um=dict(x=-.8,y=-.17,z=0.),field_probe_um=dict(x=.75,y=.15,z=0.),solver='meep',device='cpu')


def probe_arrays(data,metadata):
    times,fields=data['probe_times_fs'],data['probe_electric']
    if (times.ndim!=1 or len(times)<2 or len(times)>16384 or fields.shape!=(len(times),3)
            or not all(np.isfinite(v).all() for v in (times,fields)) or not np.all(np.diff(times)>0)
            or times[0]<0. or times[-1]>metadata['actual_duration_fs']+1e-7
            or len(times)!=metadata['field_probe']['samples']):
        raise ValueError('Stored physical probe fields or native time grid are inconsistent.')
    return times,fields


def probe_response(output):
    path=Path(output)
    metadata=json.loads((path/'metadata.json').read_bytes())
    cfg=metadata['config'];probe=metadata['field_probe']
    if cfg['field_probe_um']!=probe['position_um'] or probe['components']!=['Ex','Ey','Ez']:
        raise ValueError('The recorded probe does not match its project.')
    with np.load(path/'arrays.npz',allow_pickle=False) as data:
        times,fields=probe_arrays(data,metadata)
    return dict(times_fs=times.tolist(),electric=fields.tolist(),field_components=probe['components'],
                position_um=probe['position_um'],source_um=metadata['source']['position_um'],
                wavelength_um=cfg['wavelength_um'],metadata=metadata)
