"""Measure the actual updated Ez coefficients and complex two-port response on mirrored normal axes."""
import argparse
import os
from pathlib import Path

import meep as mp
import numpy as np

from scripts.measure_evanescent_meep import collect, HIGH


def native_ez_axis(sim, kind, sign, mesh):
    gv=sim.fields.gv
    low=int(gv.little_owned_corner(mp.Ez).in_direction(mp.Y))
    high=int(gv.big_owned_corner(mp.Ez).in_direction(mp.Y))
    coords=[]; inverse=[]
    for iy in range(low,high+1,2):
        site=gv.little_owned_corner(mp.Ez)
        site.set_direction(mp.X,0)
        site.set_direction(mp.Y,iy)
        if not gv.owns(site):
            raise ValueError('Unexpected unowned Ez site inside the update strip.')
        y=sign*iy/(2*mesh)
        if min(abs(y-.115),abs(y+.115))<=1.25/mesh:continue
        # This integer native site selects the actual finite-difference coefficient.
        value=sim.structure.get_chi1inv(mp.Ez,mp.Z,site)
        if abs(value.imag)>1e-12:raise ValueError('Expected real lossless dielectric.')
        coords.append(y);inverse.append(value.real)
    coords=np.array(coords);inverse=np.array(inverse)
    expected=np.full(inverse.shape,1/HIGH**2)
    if kind=='TIR':expected[coords>.115]=1.
    elif kind=='tunnelling':expected[abs(coords)<.115]=1.
    return dict(y=coords,inverse=inverse,error=float(np.max(abs(expected-inverse))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True,type=Path)
    args=parser.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    for axis in ('forward','mirrored'):
        folder=args.data/axis;folder.mkdir(parents=True,exist_ok=True)
        for resolution in (40,80):
            for kind in ('reference','TIR','tunnelling'):
                collect(folder,kind,resolution,orientation=axis)
