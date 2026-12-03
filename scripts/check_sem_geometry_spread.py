"""Propagate the printed SEM dimension intervals while keeping the optical observations held out."""
import argparse
from itertools import product
import json
from pathlib import Path

from scripts.check_measured_corners_fem import solve
from scripts.qualify_sem_indices import materials,PUBLISHED


def measure(folder):
    output=[]
    for sample in PUBLISHED['measurement']:
        width=sample['bottom_nm']
        # The middle micrograph prints both top and bottom without uncertainty on width.
        half_width=0. if width==606.7 else 4.
        conditions=[]
        for delta,dh in product(sorted(set([-half_width,half_width])),[-1.,1.]):
            base=(width+delta)/1000
            height=(211+dh)/1000
            decrement=.0217 if not half_width else height*(21.7/211)
            top=base-decrement
            trials=[]
            for d in (-2.5,0.,2.5):
                path=folder/f'spread-{width}-dw{delta}-dh{dh}-offset{d}.json'
                if not path.exists():
                    wave=1.55+d/1000
                    si,oxide=materials(wave)
                    row=solve(base,height,14,3.,False,2,top=top,wavelength=wave,core=si,cladding=oxide,guess=si*.998)
                    with path.open('x') as f:
                        json.dump(row,f,allow_nan=False);f.write('\n')
                row=json.loads(path.read_bytes())
                if row['quasi_te_fraction']<.85:
                    raise ValueError('The fundamental quasi-TE branch is ambiguous.')
                trials.append(row['neff'])
            conditions.append(dict(base_nm=base*1000,top_nm=top*1000,height_nm=height*1000,
                                   neff=trials[1],ng=trials[1]-1.55*(trials[2]-trials[0])/.005))
        ranges={}
        for key in ('neff','ng'):
            a=min(t[key] for t in conditions);b=max(t[key] for t in conditions)
            mean,error=sample[key]
            ranges[key]=dict(sampled_range=[a,b],measured_interval=[mean-error,mean+error],
                             intervals_overlap=(a<=mean+error and b>=mean-error))
        output.append(dict(width_label_nm=width,sampled_corners=conditions,comparison=ranges))
        print(width,ranges,flush=True)
    return dict(source='independent-sem-index-protocol.json',
                conditions='Sampled SEM width and height endpoints. The middle width has no printed uncertainty. '
                           'Sidewall decrement in the outer devices follows the measured middle slope. '
                           'These are deterministic samples of a geometry range, not probabilities or a fit.',
                cases=output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();out=measure(a.folder)
    with a.output.open('x') as f:
        json.dump(out,f,allow_nan=False,indent=2);f.write('\n')
