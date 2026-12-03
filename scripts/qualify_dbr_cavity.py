"""Acquire the preregistered passive DBR study in the selected native Meep environment."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
PROTOCOL=ROOT/'docs/verification/dbr-loss-protocol.json'


def acquire(state):
    from backend.dbr_cavity import acquire,design
    cfg=json.loads(PROTOCOL.read_bytes())['runs']
    state.mkdir(parents=True,exist_ok=True)
    registered=state/PROTOCOL.name
    if registered.exists() and registered.read_bytes()!=PROTOCOL.read_bytes():raise ValueError('Protocol changed.')
    if not registered.exists():registered.write_bytes(PROTOCOL.read_bytes())
    for loss in (.04,0.):
        pairs=cfg['mirror_pairs_lossy'] if loss else cfg['mirror_pairs_lossless']
        for res in (cfg['meshes'] if loss else cfg['lossless_meshes']):
            for left,right in pairs:
                base=state/(f'n{left}-{right}-r{res}'+('-absorbing' if loss else '-transparent'))
                marker=base.with_suffix('.json');archive=base.with_suffix('.npz')
                if marker.exists():
                    if json.loads(marker.read_bytes())['arrays_sha256']!=hashlib.sha256(archive.read_bytes()).hexdigest():
                        raise ValueError('Previously saved cavity trace checksum changed.')
                    continue
                config=design(left,right,res,loss)
                impl=hashlib.sha256((ROOT/'backend/dbr_cavity.py').read_bytes()).hexdigest()
                arrays,meta=acquire(config)
                with archive.open('xb') as f:np.savez_compressed(f,**arrays)
                meta.update(config=config,implementation_sha256=impl,protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                    arrays_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
                with marker.open('x') as f:json.dump(meta,f,indent=2,allow_nan=False)
                print(base.name,len(arrays['time_um_c']),round(meta['wall_seconds'],3),'s',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['acquire','analyze'])
    p.add_argument('--state',type=Path,required=True);p.add_argument('--receipt',type=Path)
    args=p.parse_args()
    if args.action=='acquire':acquire(args.state.resolve())
    else:
        from analyze_dbr_cavity import analyze
        analyze(args.state.resolve(),args.receipt)
