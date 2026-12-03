"""Extract unscaled, signed 1550 nm samples in the illuminated center plane of each measured grating."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.qualify_fiber_apertures import sha

ROOT=Path(__file__).resolve().parents[1]


def extract(path):
    receipt=json.loads((path/'report.json').read_bytes())
    archive=path/'arrays.npz'
    if sha(archive)!=receipt['arrays_sha256'] or not receipt['passed'] or receipt['actual_device']!='cuda:0':
        raise ValueError('Require the exact original native finite-grating array archive.')
    spec=receipt['field_preview']
    if (spec['array'],spec['index'],spec['axis_order'],spec['component'],spec['wavelength_um'])!=('dev_center_fields',[1],'xy','Ey',1.55):
        raise ValueError('Unexpected field descriptor or wavelength.')
    r=receipt['settings']['resolution']
    pml=receipt['stages']['device']['pml_cells']
    with np.load(archive,allow_pickle=False) as raw:
        grid_x,grid_y,grid_z=(raw['dev_grid_'+axis+'_um'] for axis in 'xyz')
        field=raw[spec['array']][1].real
        np.testing.assert_array_equal(spec['horizontal_um'],grid_x[pml:-pml])
        np.testing.assert_array_equal(spec['vertical_um'],grid_z[pml:-pml])
        if field.shape!=(len(grid_x)-2*pml,len(grid_z)-2*pml) or field.dtype!=np.float32:
            raise ValueError('Unexpected phasor grid shape or precision.')
        # FDTDX exact_interpolation returns all six fields at E_z (i,j,k+1/2).
        # The saved coordinate arrays identify scalar-cell centers (i+1/2,j+1/2,k+1/2).
        x=grid_x[pml:-pml]-.5/r
        y=float(grid_y[len(grid_y)//2]-.5/r)
        z=grid_z[pml:-pml]
        np.testing.assert_allclose(y,0,rtol=0,atol=1e-12)
        xi=np.flatnonzero((x>=-.2)&(x<=5.2))
        zi=np.flatnonzero((z>=-.35)&(z<=.8))
        dx=np.diff(x[xi]);dz=np.diff(z[zi])
        np.testing.assert_allclose(dx,1/r,rtol=0,atol=1e-12)
        np.testing.assert_allclose(dz,1/r,rtol=0,atol=1e-12)
        subset=np.ascontiguousarray(field[np.ix_(xi,zi)].T,dtype='<f4')
        if not np.isfinite(subset).all() or not (subset.min()<0<subset.max()):
            raise ValueError('Expected finite positive and negative native field samples.')
        content=subset.tobytes()
        encoded=base64.b64encode(content).decode('ascii')
        decoded=np.frombuffer(base64.b64decode(encoded,validate=True),dtype='<f4').reshape(subset.shape)
        np.testing.assert_array_equal(subset,decoded)
        return dict(source_arrays_sha256=receipt['arrays_sha256'],source_array=spec['array'],source_component=1,
                    wavelength_um=1.55,horizontal_axis='x',vertical_axis='z',sample_y_um=0.,dx_um=1/r,dz_um=1/r,
                    component='Re(Ey)',units='native solver units',source_shape=list(field.T.shape),
                    horizontal_um=x[xi].tolist(),vertical_um=z[zi].tolist(),
                    crop_index_xz=[[int(xi[0]),int(xi[-1])+1],[int(zi[0]),int(zi[-1])+1]],
                    peak_abs=float(np.max(np.abs(subset))),encoding='base64-float32-little-endian-row-major-z-x',
                    sample_sha256=hashlib.sha256(content).hexdigest(),payload=encoded)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('runs',type=Path,nargs='+')
    cli.add_argument('--output',type=Path,required=True)
    o=cli.parse_args()
    crops=[extract(p) for p in o.runs]
    if len({c['source_arrays_sha256'] for c in crops})!=len(crops):
        raise ValueError('Duplicate native acquisition.')
    with o.output.open('x') as f:
        json.dump(dict(scope='Unscaled signed real Ey phasor at 1550 nm. Contiguous full-resolution x-z samples through the illuminated teeth at y=0.',crops=crops),f,separators=(',',':'),allow_nan=False)
        f.write('\n')
