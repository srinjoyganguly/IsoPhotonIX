"""Solve the two metrology-derived trapezoids independently with full-vector fixed-frequency MPB."""
import argparse
import json
import math
from pathlib import Path
import time

import meep as mp
from meep import mpb
import numpy as np


def solve(die,r,base,height,side_angle_deg=85.,extrusion_um=1.):
    # These constants are declared modelling inputs. Width and height come from optical measurements.
    n_core,n_clad=3.48,1.44
    top=base-2*height/math.tan(math.radians(side_angle_deg))
    polygon=[mp.Vector3(0,y,z) for y,z in [(-base/2,-height/2),(base/2,-height/2),(top/2,height/2),(-top/2,height/2)]]
    rail=mp.Prism(vertices=polygon,height=extrusion_um,axis=mp.Vector3(1,0,0),material=mp.Medium(index=n_core),
                  center=mp.Vector3())
    solver=mpb.ModeSolver(num_bands=1,resolution=r,geometry_lattice=mp.Lattice(size=mp.Vector3(0,3,3)),
                          geometry=[rail],default_material=mp.Medium(index=n_clad),tolerance=1e-9,
                          mesh_size=3,deterministic=True)
    f=1/1.55
    capture={}
    def capture_field(ms,band):
        ey=np.asarray(ms.get_efield(band,bloch_phase=False)).squeeze()
        eps=np.asarray(ms.get_epsilon()).squeeze()
        ey2=abs(ey)**2
        frac=float((eps*ey2[...,1]).sum()/(eps[...,None]*ey2).sum())
        capture.update(electric_y_fraction=frac,computed_frequency_per_um=float(ms.freqs[band-1]),
                       group_velocity=float(ms.compute_one_group_velocity_component(mp.Vector3(1,0,0),band)),
                       grid_shape=list(eps.shape),
                       sampled_silicon_equivalent_area_um2=float(((eps-n_clad**2)/(n_core**2-n_clad**2)).sum()/r**2))
    started=time.monotonic()
    k=solver.find_k(mp.NO_PARITY,f,1,1,mp.Vector3(1,0,0),1e-9,2.35*f,n_clad*f,n_core*f,capture_field)[0]
    if capture.get('electric_y_fraction',0.)<=.5 or abs(capture['computed_frequency_per_um']-f)>1e-6:
        raise ValueError('Native fundamental polarization or frequency root did not qualify.')
    return dict(die=die,mesh=r,invariant_extrusion_um=extrusion_um,bottom_width_um=base,top_width_um=top,height_um=height,neff=float(k/f),
                elapsed_cpu_worker_s=time.monotonic()-started,**capture)


def main(root,out):
    mp.verbosity(0);mpb.verbosity(0)
    records=[]
    for die in ('center','edge'):
        evidence=json.loads((root/(die+'-extraction.json')).read_bytes())
        profile=json.loads((root/(die+'-receipt.json')).read_bytes())['report']
        base=evidence['optically_extracted_mean_base_width_nm']/1000
        height=evidence['optically_extracted_mean_height_nm']/1000
        for r in (64,96):
            row=solve(die,r,base,height)
            rail=profile['rails'][0]
            if abs(row['top_width_um']-rail['top_width_um'])>1e-12 or abs(rail['base_width_um']-base)>1e-12:
                raise ValueError('The native trapezoid differs from the editable geometry.')
            records.append(row)
    receipt=dict(schema='isophotonix-extracted-corner-validation-v1',mpb_version=mpb.__version__,source='https://doi.org/10.1364/PRJ.6.001008',
                 records=records,relative_mesh_change_neff={die:abs(records[i+1]['neff']/records[i]['neff']-1)
                 for die,i in [('center',0),('edge',2)]},cladding_index=1.44,core_index=3.48)
    with out.open('x') as f:json.dump(receipt,f,allow_nan=False,indent=2);f.write('\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path,nargs='?',help='combined report for the original two-mesh protocol')
    parser.add_argument('--meshes',nargs='+',type=int)
    parser.add_argument('--extrusion-um',type=float,default=1.)
    args=parser.parse_args()
    if args.meshes is None:
        if args.output is None:parser.error('Select an output or individual --meshes.')
        main(args.root,args.output)
    else:
        if args.extrusion_um<=0 or not math.isfinite(args.extrusion_um):
            parser.error('Supply a finite positive extrusion through the invariant axis.')
        mp.verbosity(0)
        mpb.verbosity(0)
        for mesh in args.meshes:
            for die in ('center','edge'):
                source=json.loads((args.root/(die+'-extraction.json')).read_bytes())
                base=source['optically_extracted_mean_base_width_nm']/1000
                height=source['optically_extracted_mean_height_nm']/1000
                row=solve(die,mesh,base,height,extrusion_um=args.extrusion_um)
                path=args.root/f'{die}-invariant-r{mesh}-span{args.extrusion_um:g}.json'
                text=json.dumps(row,allow_nan=False,indent=2)
                with path.open('x') as out:out.write(text+'\n')
