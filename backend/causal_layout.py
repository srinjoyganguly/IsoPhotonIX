"""Patterned causal solid example and validated access to the physical point probe."""
from copy import deepcopy
import hashlib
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


def example_uniaxial_layout():
    """Finite patterned dielectric with independently assigned lab-frame optic axes."""
    from .layout_study import LayoutStudy
    config=example_causal_layout().model_dump()
    geometry=config['geometry']
    geometry['name']='Patterned finite uniaxial guide'
    materials=[]
    for i,(ordinary,extraordinary,theta,phi) in enumerate([(1.6,2.1,58.,35.),(1.5,1.85,65.,-25.)]):
        key=('guide-crystal','inclusion-crystal')[i]
        mat=dict(id=key,name=('Guide crystal','Inclusion crystal')[i],model='uniaxial',
            n_ordinary=ordinary,n_extraordinary=extraordinary,polar_deg=theta,azimuth_deg=phi,
            reference_wavelength_um=1.55,source='Synthetic reciprocal benchmark.',
            notes='Nondispersive real uniaxial tensor. Angles are in the scene Cartesian frame.')
        materials.append(mat)
        geometry['objects'][i].update(material_id=key,refractive_index=ordinary)
    geometry['materials']=materials
    return LayoutStudy.model_validate(config)


def probe_arrays(data,metadata):
    times,fields=data['probe_times_fs'],data['probe_electric']
    if (times.ndim!=1 or len(times)<2 or len(times)>16384 or fields.shape!=(len(times),3)
            or not all(np.isfinite(v).all() for v in (times,fields)) or not np.all(np.diff(times)>0)
            or times[0]<0. or times[-1]>metadata['actual_duration_fs']+1e-7
            or len(times)!=metadata['field_probe']['samples']):
        raise ValueError('Stored physical probe fields or native time grid are inconsistent.')
    return times,fields


def tensor_records(data,metadata):
    """Verify declared constitutive tensors, native samples and the physical lab-frame sites."""
    from .geometry_draft import uniaxial_tensor
    cfg=metadata['config'];scene=cfg['geometry']
    mats={m['id']:m for m in scene.get('materials',[])}
    bound=[(i,o,mats[o['material_id']]) for i,o in enumerate(scene['objects'],1)
           if mats.get(o.get('material_id'),{}).get('model')=='uniaxial']
    if not bound:
        return []
    spec=metadata['geometry_translation'];rows=metadata.get('dielectric_tensors')
    if not spec.get('native_uniaxial') or not isinstance(rows,list) or len(rows)!=len(bound):
        raise ValueError('Native dielectric tensor evidence is missing or incomplete.')
    lab=data['design_object_labels'].transpose(2,1,0)
    if list(lab.shape)!=spec['grid'] or hashlib.sha256(lab.tobytes()).hexdigest()!=spec['label_xyz_sha256']:
        raise ValueError('The physical material label grid does not match its captured checksum.')
    indices=data['tensor_sample_labels'];positions=data['tensor_sample_positions_um'];inverse=data['tensor_native_inverse_xyz']
    if (indices.ndim!=1 or indices.dtype.kind not in 'iu' or len(set(indices.tolist()))!=len(indices)
        or positions.shape!=(len(indices),3) or inverse.shape!=(len(indices),3,3)
        or not (np.isfinite(inverse).all() and np.isfinite(positions).all())):
        raise ValueError('Native dielectric tensor sample arrays have inconsistent dimensions or values.')
    homogeneous=np.ones(lab.shape,dtype=bool)
    for i in (-1,0,1):
        for j in (-1,0,1):
            for k in (-1,0,1):
                homogeneous &= lab==np.roll(lab,(i,j,k),(0,1,2))
    sampled_labels=[]
    axes=[data['design_'+a+'_um'] for a in 'xyz']
    for row,(label,obj,mat) in zip(rows,bound,strict=True):
        expected=np.asarray(uniaxial_tensor(mat),float)
        bulk=homogeneous&(lab==label)
        if (row.get('label')!=label or row.get('object_id')!=obj['id'] or row.get('material_id')!=mat['id']
            or row.get('axis_frame')!='scene Cartesian' or any(row.get(k)!=mat[k] for k in ('polar_deg','azimuth_deg','n_ordinary','n_extraordinary'))
            or row.get('homogeneous_cells')!=int(bulk.sum()) or not np.allclose(row['epsilon_relative_xyz'],expected,rtol=0,atol=1e-12)):
            raise ValueError('A constitutive tensor record differs from its physical scene.')
        if not np.any(bulk):
            if 'native_inverse_epsilon_xyz' in row or 'position_um' in row:
                raise ValueError('A tensor has no homogeneous cells for the reported sample.')
            continue
        hits=np.flatnonzero(indices==label)
        if len(hits)!=1:raise ValueError('A native material tensor sample is missing.')
        idx=hits[0];sampled_labels.append(label)
        pos=positions[idx]
        cell=tuple(int(np.abs(axis-v).argmin()) for axis,v in zip(axes,pos))
        error=float(abs(inverse[idx]-np.linalg.inv(expected)).max())
        if (not bulk[cell] or any(abs(axis[i]-v)>1e-10 for axis,i,v in zip(axes,cell,pos))
            or not np.array_equal(row.get('position_um'),pos) or not np.array_equal(row.get('native_inverse_epsilon_xyz'),inverse[idx])
            or error>1e-7 or not np.isclose(row.get('maximum_inverse_error'),error,rtol=0,atol=1e-12)):
            raise ValueError('Native dielectric tensor differs from its reported physical sample or the input tensor.')
    if set(sampled_labels)!=set(indices.tolist()):raise ValueError('An unbound native tensor sample was present.')
    return rows


def probe_response(output):
    path=Path(output)
    metadata=json.loads((path/'metadata.json').read_bytes())
    cfg=metadata['config'];probe=metadata['field_probe']
    if cfg['field_probe_um']!=probe['position_um'] or probe['components']!=['Ex','Ey','Ez']:
        raise ValueError('The recorded probe does not match its project.')
    with np.load(path/'arrays.npz',allow_pickle=False) as data:
        times,fields=probe_arrays(data,metadata)
        tensors=tensor_records(data,metadata)
        ade=None
        if cfg['solver']=='fdtdx':
            from .ade_evidence import validate_ade
            ade=validate_ade(data,metadata,cfg)
    return dict(**({'dispersive_check':ade} if ade else {}),**({'dielectric_tensors':tensors} if tensors else {}),times_fs=times.tolist(),electric=fields.tolist(),field_components=probe['components'],
                position_um=probe['position_um'],source_um=metadata['source']['position_um'],
                wavelength_um=cfg['wavelength_um'],metadata=metadata)
