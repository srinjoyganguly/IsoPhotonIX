"""Compare optical metrology with three measured SEM profiles using pinned bulk dispersion."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.check_measured_corners_fem import solve

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'docs/verification/independent-sem-index-protocol.json'
PUBLISHED=json.loads(PROTOCOL.read_bytes())


def materials(wave):
    # Quadratic through Li's three actual 293 K index entries in this range.
    delta=(wave-1.55)/.05
    si=3.4757+.5*(3.4719-3.4799)*delta+.5*(3.4799+3.4719-2*3.4757)*delta**2
    l2=wave**2
    silica=np.sqrt(1+sum(b*l2/(l2-c*c) for b,c in
                      [(0.6961663,0.0684043),(0.4079426,0.1162414),(0.8974794,9.896161)]))
    return float(si),float(silica)


def acquire(folder, count, span=3., flip=False):
    for sample in PUBLISHED['measurement']:
        width=sample['bottom_nm']
        for offset in (-5.,-2.5,0.,2.5,5.):
            target=folder/f'w{width}-h{count}-s{span}-flip{int(flip)}-d{offset}.json'
            if target.exists():
                continue
            wave=1.55+offset/1000
            core,cladding=materials(wave)
            row=solve(width/1000,.211,count,span,flip,2,top=(width-21.7)/1000,
                      wavelength=wave,core=core,cladding=cladding,guess=core*.998)
            row.update(wavelength_um=wave,si=core,oxide=cladding,bottom_nm=width,
                       top_nm=width-21.7,protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest())
            with target.open('x') as f:
                json.dump(row,f,indent=2,allow_nan=False);f.write('\n')
            print(target.name,row['neff'],row['quasi_te_fraction'],flush=True)


def assess(folder):
    cases=[]
    h=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    for sample in PUBLISHED['measurement']:
        width=sample['bottom_nm']
        meshes=[]
        for n,span,flip in [(8,3.,False),(14,3.,False),(14,4.,True)]:
            rows={d:json.loads((folder/f'w{width}-h{n}-s{span}-flip{int(flip)}-d{d}.json').read_bytes())
                  for d in (-5.,-2.5,0.,2.5,5.)}
            if any(row['protocol_sha256']!=h for row in rows.values()):
                raise ValueError('One acquisition used a different registration.')
            center=rows[0.]
            ng={str(d):center['neff']-1.55*(rows[d]['neff']-rows[-d]['neff'])/(2*d/1000)
                for d in (5.,2.5)}
            meshes.append(dict(cells_over_height=n,span_um=span,flipped=flip,
                               neff=center['neff'],ng=ng['2.5'],ng_by_step_nm=ng,
                               minimum_te_fraction=min(r['quasi_te_fraction'] for r in rows.values()),
                               signed_field_dofs=center['vector_dofs'],worker_s=sum(r['elapsed_s'] for r in rows.values())))
        fine=meshes[1]
        num=dict(neff_mesh=abs(meshes[0]['neff']-fine['neff']),ng_mesh=abs(meshes[0]['ng']-fine['ng']),
                 neff_window=abs(meshes[2]['neff']-fine['neff']),ng_window=abs(meshes[2]['ng']-fine['ng']),
                 derivative_step=max(abs(m['ng_by_step_nm']['5.0']-m['ng_by_step_nm']['2.5']) for m in meshes))
        stable=(max(num['neff_mesh'],num['neff_window'])<.0003
                and max(num['ng_mesh'],num['ng_window'],num['derivative_step'])<.001
                and min(m['minimum_te_fraction'] for m in meshes)>.85)
        quantities={}
        for k in ('neff','ng'):
            measured,uncertainty=sample[k]
            diff=fine[k]-measured
            quantities[k]=dict(simulated=fine[k],measured=measured,quoted_half_width=uncertainty,
                               signed_difference=diff,inside_published_band=abs(diff)<=uncertainty)
        cases.append(dict(bottom_nm=width,top_nm=width-21.7,results=quantities,mesh_controls=meshes,
                          numerical_checks=num,numerically_qualified=stable))
    return dict(protocol_sha256=h,protocol=PROTOCOL.name,profiles=cases,
                material_sources=['https://doi.org/10.1063/1.555624','https://doi.org/10.1364/JOSA.55.001205'],
                reference='https://doi.org/10.1109/JLT.2015.2476603')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--assess',type=Path)
    args=p.parse_args()
    if args.assess:
        result=assess(args.folder)
        with args.assess.open('x') as f:
            json.dump(result,f,allow_nan=False,indent=2);f.write('\n')
    else:
        args.folder.mkdir(exist_ok=True,parents=True)
        for n,span,flip in [(8,3.,False),(14,3.,False),(14,4.,True)]:
            acquire(args.folder,n,span,flip)
