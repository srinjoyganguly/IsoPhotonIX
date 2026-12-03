"""Sample both physical sides of discontinuous E on the unchanged vendor observation grid."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from skfem import Basis, ElementTriP0, MeshTri
from femwell.maxwell.waveguide import compute_modes
from scripts.check_measured_corners_fem import grid_axis
from scripts.measure_strip_area_fem import areas
from scripts.check_strip_observation_grid import PRINTED, measured

ROOT=Path(__file__).resolve().parents[1]


def sampled_modes(count, flip, grid, epsilon):
    x=grid_axis(.5,4.,round(count*.5/.22));y=grid_axis(.22,4.,count)
    mesh=MeshTri.init_tensor(x,y)
    if flip:
        mesh=MeshTri(np.asarray([-mesh.p[0],mesh.p[1]]),mesh.t)
    basis=Basis(mesh,ElementTriP0(),intorder=8)
    centres=mesh.p[:,mesh.t].mean(axis=1)
    silicon=(abs(centres[0])<.25)&(abs(centres[1])<.11)
    area=float(np.sum(basis.dx[silicon]))
    if abs(area-.11)>1e-12:raise ValueError("Incorrect finite-element silicon area.")
    started=time.monotonic()
    modes=compute_modes(basis,np.where(silicon,epsilon[0],epsilon[1]),1.55,num_modes=3,order=2,metallic_boundaries=True,n_guess=3.45)
    fields={}
    for name,pick in (('quasi_TE',lambda m:m.te_fraction>.8),('quasi_TM',lambda m:m.te_fraction<.2)):
        mode=max((m for m in modes if pick(m) and 1.46<m.n_eff.real<3.48),key=lambda m:m.n_eff.real)
        fields[name]=measure(mode,grid)
    return dict(cells_over_height=count,silicon_area_um2=area,flipped=flip,seconds=time.monotonic()-started,modes=fields)


def measure(mode, grid):
    (transverse,bt),(longitudinal,bl)=mode.basis.split(mode.E)
    ey,ez=np.meshgrid(grid['y'],grid['z']-.11,indexing='ij')
    nodes=np.array([ey.ravel(),ez.ravel()])
    if np.max(abs(nodes))>=2.:raise ValueError("Vendor observation is outside the registered physical window.")
    weights=grid['w'].ravel()
    def effective(intensity, fourth):
        return float(np.dot(intensity,weights)**2/np.dot(fourth,weights))
    rows=[]
    for delta in (1e-6,1e-5):
        samples=[]; labels=[]
        for a,b in ((-1,-1),(-1,1),(1,-1),(1,1)):
            coords=nodes+np.array([[a*delta],[b*delta]])
            e_parts=[]
            for group in np.array_split(coords, 40, axis=1):
                et=bt.interpolator(transverse)(group)
                el=bl.interpolator(longitudinal)(group)
                e_parts.append(np.vstack([et,el]))
            samples.append(np.hstack(e_parts))
            labels.append((abs(coords[0])<.25)&(abs(coords[1])<.11))
        e=np.asarray(samples);core=np.asarray(labels)
        if e.shape!=(4,3,nodes.shape[1]) or not np.isfinite(e).all():
            raise ValueError("Unexpected sampling layout for finite-element E.")
        intensity=np.sum(abs(e)**2,axis=1)
        mixed=core.any(axis=0)&(~core).any(axis=0)
        values={'equal_moments':effective(intensity.mean(axis=0),(intensity**2).mean(axis=0))}
        for name,include in (('equal_field',np.ones_like(core)),('silicon_side',core),('cladding_side',~core)):
            use=np.where(mixed[None,:],include,True)
            vector=np.sum(e*use[:,None,:],axis=0)/np.sum(use,axis=0)
            i=np.sum(abs(vector)**2,axis=0)
            values[name]=effective(i,i**2)
        rows.append(dict(offset_um=delta,boundary_nodes=int(mixed.sum()),area_um2=values))
    return dict(physical=areas(mode),observations=rows)


def main(folder,out):
    grid=measured(folder,15)
    fields=json.loads((folder/'tidy-r15-native.json').read_bytes())
    epsilon=np.array([complex(*parts) for parts in fields['geometry']['native_epsilon']])
    rows=[]
    out.mkdir(parents=True,exist_ok=True)
    for count,flip in ((14,False),(22,True)):
        path=out/f'fem-{count}.json'
        if path.exists():raise FileExistsError(path)
        row=sampled_modes(count,flip,grid,epsilon)
        path.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
        print(path,flush=True);rows.append(row)
    proof=ROOT/'docs/verification'
    previous=json.loads((proof/'strip-area-independent-fem.json').read_bytes())['comparison']
    gates={}
    for j,key in enumerate(('quasi_TE','quasi_TM')):
        a,b=[r['modes'][key] for r in rows]
        physical=b['physical']['area_um2']
        spacing=max(abs(m['observations'][1]['area_um2'][k]/m['observations'][0]['area_um2'][k]-1)
                    for m in (a,b) for k in b['observations'][0]['area_um2'])
        first=a['observations'][0]['area_um2'];last=b['observations'][0]['area_um2']
        mesh_change={k:abs(last[k]/first[k]-1) for k in last}
        err=last['equal_field']/PRINTED[j]-1
        gates[key]=dict(continuum_reproduction=abs(physical/previous[key]['full_area_um2']-1)<.001,
                        continuum_mesh=abs(physical/a['physical']['area_um2']-1)<.01,
                        maximum_offset_change=spacing,offset_pass=spacing<.001,
                        relative_mesh_change=mesh_change,all_conventions_mesh_pass=all(v<.01 for v in mesh_change.values()),
                        signed_equal_field_vs_printed=float(err),printed_equal_field_pass=bool(abs(err)<=.01))
    result=dict(protocol_sha256=hashlib.sha256((proof/'strip-interface-observation-protocol.json').read_bytes()).hexdigest(),
                default_grid_raw_sha256=grid['sha256'],source_material_eps=fields['geometry']['native_epsilon'],
                printed_area_um2=PRINTED.tolist(),stages=rows,gates=gates)
    with (out/'result.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(gates),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();main(a.folder,a.out)
