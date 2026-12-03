"""One recoverable finite-grating Yee state plus verified native observation windows."""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def durable_json(path,obj):
    temp=path.with_name('.write-'+uuid4().hex)
    try:
        with temp.open('x') as f:
            json.dump(obj,f,sort_keys=True,allow_nan=False)
            f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def write_arrays(path,arrays,compress):
    temp=path.with_name('.write-'+uuid4().hex)
    try:
        with temp.open('xb') as f:
            save=np.savez_compressed if compress else np.savez
            save(f,**arrays)
            f.flush();os.fsync(f.fileno())
        digest=sha(temp)
        if path.exists():
            if sha(path)!=digest:
                raise ValueError('An existing checkpoint file has different contents: '+path.name)
        else:
            os.replace(temp,path)
        return digest
    finally:
        temp.unlink(missing_ok=True)


def known_file(directory,name):
    if name!=Path(name).name:
        raise ValueError('Checkpoint contains an unsafe relative name.')
    f=directory/name
    if f.is_symlink() or f.parent!=directory:
        raise ValueError('Unexpected checkpoint file destination.')
    return f


class Checkpoint:
    def __init__(self,directory,metadata,device,windows):
        self.root=directory
        self.root.mkdir(exist_ok=True,parents=True)
        self.file=self.root/'resume.json'
        self.binding={k:metadata[k] for k in ('geometry','domain','local_tooth_nm','role','fdtdx_version','jax_version','half_y_shape',
                         'source_eh_sha256','source_delay_sha256','epsilon_sha256','dt_seconds','worker_sha256','grid_implementation_sha256',
                         'observation_implementation_sha256','evolution_implementation_sha256','restart_implementation_sha256','protocol_sha256')}
        for key in ('duration_implementation_sha256','curved_geometry_sha256','fiber_implementation_sha256','physical_study','study_implementation_sha256','study_dispatch_sha256','base_grating_protocol_sha256'):
            if key in metadata:
                self.binding[key]=metadata[key]
        self.binding.update(device=str(device),device_kind=device.device_kind,windows=windows)
        self.manifest=None
        if self.file.exists():
            self.manifest=json.loads(self.file.read_bytes())
            if self.manifest.get('binding')!=self.binding:
                raise ValueError('Saved native state has a different geometry, program, solver, device or time schedule.')
            recorded=[r['end'] for r in self.manifest['windows']]
            if not recorded or recorded!=windows[:len(recorded)] or self.manifest['end']!=recorded[-1]:
                raise ValueError('Discontinuous native checkpoint schedule.')
            for row in self.manifest['windows']:
                if sha(known_file(self.root,row['file']))!=row['sha256']:
                    raise ValueError('A measured observation window changed before resume.')
    def restore(self,initial,target):
        import jax
        import jax.numpy as jnp
        if not self.manifest:
            return initial
        arr=initial[1]
        tree,structure=jax.tree_util.tree_flatten((arr.fields,arr.detector_states))
        path=known_file(self.root,self.manifest['state_file'])
        if sha(path)!=self.manifest['state_sha256']:
            raise ValueError('The latest native restart state changed.')
        leaves=[]
        with np.load(path,allow_pickle=False) as saved:
            if len(saved.files)!=len(tree):
                raise ValueError('Restart native state structure changed.')
            for i,template in enumerate(tree):
                val=saved[f'leaf_{i}']
                if val.shape!=template.shape or val.dtype!=template.dtype:
                    raise ValueError('Restart field shape or precision changed.')
                leaves.append(jax.device_put(val,target))
        fields,detectors=jax.tree_util.tree_unflatten(structure,leaves)
        return jnp.asarray(self.manifest['end'],dtype=jnp.int32),arr.aset('fields',fields).aset('detector_states',detectors)
    def save(self,state,samples,performance):
        import jax
        step=int(state[0])
        arr=state[1]
        start=self.manifest['end'] if self.manifest else 0
        if step<=start or performance['steps']!=step-start:
            raise ValueError('Non-increasing physical steps or invalid measured timing.')
        raw_name=f'window-{step}.npz';state_name=f'yee-{step}.npz'
        raw_hash=write_arrays(self.root/raw_name,samples,True)
        tree=jax.tree_util.tree_leaves((arr.fields,arr.detector_states))
        state_hash=write_arrays(self.root/state_name,{f'leaf_{i}':np.asarray(v) for i,v in enumerate(tree)},False)
        row=dict(start=start,end=step,file=raw_name,sha256=raw_hash,performance=performance)
        previous=self.manifest
        next_=dict(binding=self.binding,end=step,state_file=state_name,state_sha256=state_hash,
                   windows=[*(previous['windows'] if previous else []),row])
        durable_json(self.file,next_)
        self.manifest=next_
        if previous:
            old=known_file(self.root,previous['state_file'])
            if sha(old)!=previous['state_sha256']:
                raise ValueError('Prior restart changed; preserving it for inspection.')
            old.unlink()
    def mark_settled(self):
        self.manifest['settled']=True
        durable_json(self.file,self.manifest)
    def all_fields(self):
        points={}
        for row in self.manifest['windows']:
            with np.load(known_file(self.root,row['file']),allow_pickle=False) as ar:
                for k in ar.files:
                    points.setdefault(k,[]).append(ar[k])
        return {key:np.stack(vals) for key,vals in points.items()}
    def summaries(self):
        return self.manifest['windows']
    def retire(self,verified_archive):
        if not self.manifest:
            return
        rows=self.manifest['windows']
        with np.load(verified_archive,allow_pickle=False) as final:
            with np.load(known_file(self.root,rows[0]['file']),allow_pickle=False) as first:
                fields={k:final[k] for k in first.files}
            for j,row in enumerate(rows):
                f=known_file(self.root,row['file'])
                if sha(f)!=row['sha256']:
                    raise ValueError('A measured window changed before cleanup.')
                with np.load(f,allow_pickle=False) as raw:
                    if not all(np.array_equal(raw[k],fields[k][j]) for k in raw.files):
                        raise ValueError('Assembled science archive differs from its measured windows.')
        final_state=known_file(self.root,self.manifest['state_file'])
        if sha(final_state)!=self.manifest['state_sha256']:
            raise ValueError('Unexpected final restart state during cleanup.')
        for row in rows:
            known_file(self.root,row['file']).unlink()
        final_state.unlink()
        self.file.unlink()
        if not any(self.root.iterdir()):
            self.root.rmdir()
