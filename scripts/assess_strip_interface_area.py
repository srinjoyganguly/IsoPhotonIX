"""Reconstruct registered strip areas from unmodified native MPB fields."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from backend.strip_quadrature import interface_mode_areas


def main(raw, output):
    rows=[]
    for marker in sorted(raw.glob('*/measurement.json')):
        row=json.loads(marker.read_text())
        path=marker.parent/'arrays.npz'
        with path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=row['npz_sha256']:
                raise ValueError('Saved field provenance mismatch.')
        with np.load(path,allow_pickle=False) as f:
            options=dict(width_um=.5,height_um=.22,epsilon_core=12.075663669334666,epsilon_cladding=2.1249983698346497)
            args=[f[k] for k in ('y_um','z_um','electric','displacement')]
            values=interface_mode_areas(*args,**options)
            higher=interface_mode_areas(*args,**options,order=4)
        maximum=max(abs(v-higher[k])/v for k,v in values.items())
        span=(max(values.values())-min(values.values()))/values['all-faces']
        rows.append({k:row[k] for k in ['case','n_eff','area_um2','grid','npz_sha256','wall_s','versions','edge_fraction','qualified']} |
                    dict(one_sided_um2=values,relative_quadrature_error=maximum,relative_corner_spread=span))
        print(row['case'],row['area_um2'],values['all-faces'],span,maximum,flush=True)
    if len(rows)!=11:raise ValueError('Expected every registered native capture.')
    data=dict(schema='strip-interface-qualification-v1',printed_um2=.35608204,local_tidy3d_um2=.34053452274394286,
              protocol=['mode-material-controls-protocol.json','strip-interface-quadrature-protocol.json'],rows=rows)
    output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    main(a.raw,a.output)
