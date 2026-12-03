"""Compute a second finite-height die-mean eigenmode using the local Tidy3D solver."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import tidy3d as td
from tidy3d.plugins.mode import ModeSolver


def fitted_boundaries(edges, spacing, limit=1.5):
    """Place physical silicon faces on grid boundaries independently in each transverse axis."""
    interior = []
    for a,b in zip(edges[:-1],edges[1:]):
        interior.extend(np.linspace(a,b,max(1,math.ceil((b-a)/spacing))+1)[:-1])
    interior.append(edges[-1])
    upper=[]
    x=edges[-1];step=spacing
    while x<limit:
        step=min(step*1.18,.065)
        x=min(x+step,limit)
        upper.append(x)
    return np.r_[-np.asarray(upper)[::-1],interior,upper]


def check(die,root,grid,fit=False):
    d=json.loads((root/(die+'-extraction.json')).read_bytes())
    width=d['optically_extracted_mean_base_width_nm']/1000
    height=d['optically_extracted_mean_height_nm']/1000
    top=width-2*height*math.tan(math.radians(5.))
    prism=td.PolySlab(axis=0,slab_bounds=(-.6,.6),
                      vertices=[(-width/2,-height/2),(width/2,-height/2),(top/2,height/2),(-top/2,height/2)])
    structure=td.Structure(geometry=prism,medium=td.Medium(permittivity=3.48**2))
    # Full plane, explicit independent Cartesian grid, local sparse modal solver.
    boundaries=np.linspace(-1.5,1.5,3*grid+1)
    y=fitted_boundaries([-width/2,-top/2,top/2,width/2],1/grid) if fit else boundaries
    z=fitted_boundaries([-height/2,height/2],1/grid) if fit else boundaries
    sim=td.Simulation(size=(.2,3.,3.),medium=td.Medium(permittivity=1.44**2),run_time=1e-12,
        structures=[structure],grid_spec=td.GridSpec(grid_x=td.UniformGrid(dl=.05),
        grid_y=td.CustomGridBoundaries(coords=y),grid_z=td.CustomGridBoundaries(coords=z)),
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    plane=td.Box(center=(0,0,0),size=(0,3.,3.))
    solver=ModeSolver(simulation=sim,plane=plane,mode_spec=td.ModeSpec(num_modes=1,target_neff=2.4,precision='double'),
                      freqs=[td.C_0/1.55])
    start=time.monotonic()
    result=solver.solve()
    n=complex(result.n_complex.values.ravel()[0])
    return dict(die=die,resolution=grid,neff=n.real,neff_imag=n.imag,seconds=time.monotonic()-start,
                mode_index=0, fitted_interfaces=fit, transverse_cells=[len(y)-1,len(z)-1],tidy3d_version=td.__version__,backend='local CPU mode solver')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--meshes',type=int,nargs='+',default=[48,80])
    parser.add_argument('--fit-interfaces',action='store_true',help='place grid lines on the physical top, bottom and lateral corner coordinates')
    args=parser.parse_args()
    for r in args.meshes:
        for die in ('center','edge'):
            out=args.root/f"{die}-tidy-{'fit-' if args.fit_interfaces else ''}r{r}.json"
            if out.exists():raise FileExistsError(out)
            row=check(die,args.root,r,fit=args.fit_interfaces)
            with out.open('x') as f:json.dump(row,f,indent=2);f.write('\n')
            print(die,r,row['neff'],flush=True)
