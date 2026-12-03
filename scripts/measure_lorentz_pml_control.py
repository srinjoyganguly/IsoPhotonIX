"""Repeat the registered single-site Lorentz ratio using a thicker absorber."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from qualify_fdtdx_lorentz import case_config
from backend.project import normalize_project

ROOT=Path(__file__).resolve().parents[1]
PROTO=ROOT/'docs/verification/mode-material-controls-protocol.json'
DIGEST='c79ef612505dc5bb47a2397518e9023490cae14515eebc5a82371cf48f8ed598'


def acquire(root,study):
    if hashlib.sha256(PROTO.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('Optical acquisition registration changed.')
    for r in (20,28):
        for solver in ('meep','fdtdx'):
            for role in ('full','weak'):
                dst=root/f'{solver}-r{r}-{role}'
                cfg=case_config(solver,'cpu',r,90,role=='weak','common')
                if study=='pml':
                    cfg['pml_um']+=.25
                    domain=cfg['geometry']['domain']
                    for axis in 'xyz':
                        domain[axis]=round(domain[axis]+.5,12)
                else:
                    cfg['interface_sampling']='yee-half-open'
                try:
                    project=normalize_project(cfg)
                except ValueError as exc:
                    if study!='pml' or r!=28 or '1.2 billion cell updates' not in str(exc):raise
                    dst.with_suffix('.admission.json').write_text(json.dumps({
                        'solver':solver,'mesh':r,'role':role,'admitted':False,'attempted_config':cfg,
                        'reason':'The native project requires more than 1.2 billion cell updates.'},indent=2)+'\n')
                    continue
                doc=project.model_dump_json(indent=2)
                path=dst.with_suffix('.json')
                if path.exists() and path.read_text()!=doc:
                    raise ValueError(f'Existing definition differs for {dst.name}.')
                if not path.exists():path.write_text(doc)
                if (dst/'metadata.json').exists():
                    if json.loads((dst/'metadata.json').read_bytes())['config']!=cfg:raise ValueError('Stale native result.')
                    continue
                with dst.with_suffix('.log').open('x') as log:
                    subprocess.run([sys.executable,'-m','isophotonix','run',str(path),'--output',str(dst)],
                                   check=True,stdout=log,stderr=subprocess.STDOUT)
                m=json.loads((dst/'metadata.json').read_bytes())
                if m['config']!=cfg or m['device']!='cpu':raise ValueError('Unexpected native target.')
                print(dst.name,m['grid_shape'],m['time_steps'],m['timings']['total_s'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--study',choices=('pml','half-open'),default='pml')
    opts=parser.parse_args()
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[-1]})
    opts.data.mkdir(parents=True,exist_ok=True)
    acquire(opts.data.resolve(),opts.study)
