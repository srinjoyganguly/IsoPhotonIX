"""Publish actual complex native samples for the four-port fixture with their physical coordinates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sampled(directory):
    record=json.loads((directory/'record.json').read_bytes())
    native=directory/'plane.npz'
    if hashlib.sha256(native.read_bytes()).hexdigest()!=record['arrays_sha256']:
        raise ValueError('The native spatial data checksum differs from its acquisition receipt.')
    if not record['settled'] or record['maximum_complex_remeasurement_error']>1e-9:
        raise ValueError('The spatial run must reproduce the original signed scattering column.')
    with np.load(native,allow_pickle=False) as arrays:
        x,y,z=(arrays[name+'_um'] for name in 'xyz')
        field=arrays['Ey_per_incident_mode']
        if (field.shape!=(len(x),len(y)) or list(field.shape)!=record['native_shape_xy'] or z.tolist()!=[0.]
                or not np.isfinite(field).all() or not np.all(np.diff(x)>0) or not np.all(np.diff(y)>0)):
            raise ValueError('The native XY plane must match the declared sampling grid.')
        i=np.arange(0,len(x),2)
        j=np.arange(0,len(y),2)
        display=field[np.ix_(i,j)].T
        return dict(schema='isophotonix-circuit-measured-xy-v1',acquisition=record,display_stride_xy=[2,2],
                    x_um=x[i].tolist(),y_um=y[j].tolist(),real=display.real.tolist(),imaginary=display.imag.tolist(),
                    native_peak=float(abs(field).max()),native_phase_reference='Measured left-lower forward incident modal amplitude.',
                    complete_field='Run the direct Meep example and scripts/measure_hierarchy_field.py for the original native sampling.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    with args.output.open('x') as f:
        json.dump(sampled(args.source),f,separators=(',',':'),allow_nan=False)
        f.write('\n')
