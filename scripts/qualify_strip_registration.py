"""Measure finite-window and physical-interface registration effects on full-vector MPB area."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from backend.strip_mode_solver import _solve

PROTOCOL = Path('docs/verification/mode-material-controls-protocol.json')
DIGEST = 'c79ef612505dc5bb47a2397518e9023490cae14515eebc5a82371cf48f8ed598'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(folder):
    if sha(PROTOCOL) != DIGEST:
        raise ValueError('Registration differs from the acquisition design.')
    cases = [(r, 3, 3) for r in (100, 150, 200, 250, 300)]
    cases.extend((r, width, subpixel) for r in (100, 200) for width, subpixel in [(4, 3), (3, 1), (3, 7)])
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for r, width, subpixel in cases:
        key = f'r{r}-w{width}-m{subpixel}'
        target = folder / key
        marker = target / 'measurement.json'
        identities = {p: sha(Path(p)) for p in ('backend/strip_mode_solver.py','backend/mode_area.py',__file__)}
        if marker.exists():
            row = json.loads(marker.read_bytes())
            if row['sources'] != identities or row['npz_sha256'] != sha(target/'arrays.npz'):
                raise ValueError(f'Changed acquisition {key}.')
        else:
            target.mkdir()
            physical = dict(width_um=.5, height_um=.22, core_index=math.sqrt(12.075663669334666),
                            cladding_index=math.sqrt(2.1249983698346497),span_y_um=width,span_z_um=width,
                            wavelength_um=1.55,resolution=r,family='quasi-TM')
            meta = _solve(physical, target, subpixel_mesh=subpixel)
            with np.load(target/'arrays.npz',allow_pickle=False) as raw:
                intensity = np.sum(np.abs(raw['electric'])**2,axis=0)
                dA = width**2/intensity.size
                area = dA*float(intensity.sum())**2/float(np.sum(intensity**2))
                power = dA*float(raw['power_x'].sum())
            if abs(area-meta['metrics']['mode_area_um2']) > 1e-10 or abs(power-1)>1e-10:
                raise ValueError('Native field reconstruction failed.')
            row = dict(case=key,resolution=r,width_um=width,subpixel=subpixel,grid=meta['grid_shape_yz'],
                       n_eff=meta['metrics']['n_eff'],area_um2=area,power=power,
                       edge_fraction=meta['metrics']['edge_intensity_fraction'],qualified=meta['metrics']['qualified'],
                       versions=meta['versions'],wall_s=meta['timings']['total_s'],npz_sha256=sha(target/'arrays.npz'),
                       sources=identities,protocol_sha256=DIGEST)
            marker.write_text(json.dumps(row,indent=2)+'\n')
        rows.append(row)
        print(key,row['n_eff'],row['area_um2'],row['wall_s'],flush=True)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    args=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    run(args.data)
