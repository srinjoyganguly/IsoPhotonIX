"""Read native Meep update tensors at FDTDX electric-field positions beside every material face."""
import argparse
import hashlib
import json
from pathlib import Path

import meep as mp
import numpy as np
from backend.voxel_material import cuboid_ranges, native_medium, native_cuboids

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'docs/verification/lorentz-yee-faces-protocol.json'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def audit(folder,r,shift):
    current=ROOT/'datasets/fdtdx-lorentz-fixed-current'
    marker=current/f'fdtdx-cpu-r{r}-90fs-full-common-source.json'
    src=current/'runs'/json.loads(marker.read_bytes())['job']
    cfg=json.loads((src/'config.json').read_bytes())
    with np.load(src/'arrays.npz',allow_pickle=False) as raw:
        labels=raw['design_object_labels'].T.copy()
    dims=np.array(labels.shape)
    materials={m['id']:m for m in cfg['geometry']['materials']}
    scene=[materials[o['material_id']] for o in cfg['geometry']['objects']]
    freq=1/cfg['wavelength_um'];expected=[[1,1]]
    for m in scene:
        e=m['epsilon_inf']
        c=e+sum(q['delta_epsilon']*q['resonance_per_um']**2/(q['resonance_per_um']**2-freq**2-1j*q['gamma_per_um']*freq) for q in m['poles'])
        expected.append([1/e,1/c])
    expected=np.array(expected)
    media={i:native_medium(mp,m) for i,m in enumerate(scene,1)}
    boxes=cuboid_ranges(labels)
    if shift==0:
        geo=native_cuboids(mp,boxes,dims,r,media)
    else:
        geo=[]
        for label,x0,x1,y0,y1,z0,z1 in boxes:
            low=np.array([x0,y0,z0]);high=np.array([x1,y1,z1])
            geo.append(mp.Block(center=mp.Vector3(*((.5*(low+high-dims)+shift)/r)),
                                size=mp.Vector3(*((high-low)/r)),material=media[label]))
    sim=mp.Simulation(cell_size=mp.Vector3(*(dims/r)),dimensions=3,resolution=r,geometry=geo,
                      default_material=mp.Medium(epsilon=1.),eps_averaging=False,boundary_layers=[mp.PML(.5)])
    sim.init_sim()
    near=np.zeros(labels.shape,bool)
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            for dz in (-1,0,1):near |= labels!=np.roll(labels,(dx,dy,dz),(0,1,2))
    # Keep a fixed interior homogeneous sample in each material as a separately identified control.
    bulk=[np.argwhere((~near)&(labels==label))[len(np.argwhere((~near)&(labels==label)))//2] for label in np.unique(labels)]
    samples=np.vstack((np.argwhere(near),bulk))
    actual=np.empty((len(samples),3,2),complex)
    for j,q in enumerate(samples):
        base=2*q-dims
        for a,(c,d) in enumerate(zip((mp.Ex,mp.Ey,mp.Ez),(mp.X,mp.Y,mp.Z))):
            coord=base.copy();coord[a]+=1;site=mp.ivec(*map(int,coord))
            if not sim.fields.gv.owns(site):
                raise ValueError('Unexpected unused material site.')
            for k,f in enumerate((0.,freq)):
                actual[j,a,k]=sim.structure.get_chi1inv(c,d,site,f)
    sim.reset_meep()
    ref=expected[labels[tuple(samples.T)]].reshape(-1,1,2)
    diff=np.abs(actual-ref)
    name=f'r{r}-shift{shift:g}'
    target=folder/(name+'.npz');np.savez_compressed(target,samples=samples,update_labels=labels[tuple(samples.T)],reference=ref[:,0],measured=actual)
    return dict(case=name,resolution=r,shift_cells=shift,component_samples=int(len(samples)*3),bulk_samples=len(bulk)*3,
                mismatch_counts=(diff>np.array([1e-8,.005])).sum(axis=0).tolist(),
                maximum_absolute=diff.max(axis=(0,1)).tolist(),bulk_maximum=diff[-len(bulk):].max(axis=(0,1)).tolist(),
                native_sha256=sha(target),reference_config_sha256=sha(src/'config.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',required=True,type=Path)
    a=parser.parse_args();a.data.mkdir(parents=True,exist_ok=True);mp.verbosity(0)
    rows=[]
    for n in (20,28):
        for delta in (0.,-1e-7,-1e-6,-1e-8):
            row=audit(a.data,n,delta);rows.append(row);print(row['case'],row['mismatch_counts'],row['maximum_absolute'],flush=True)
    (a.data/'audit.json').write_text(json.dumps(dict(protocol_sha256=sha(PROTOCOL),rows=rows),indent=2)+'\n')
