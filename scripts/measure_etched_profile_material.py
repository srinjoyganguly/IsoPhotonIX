"""Read native Meep dielectric without evolving fields, using the frozen optical coupon and registered meshes."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import meep as mp
import numpy as np
from analyze_etched_profile import analytic_mask

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'docs/verification/etched-profile-material-protocol.json'
EXPECTED='b4b374ae953babf7aeaea9444fa1b43b7215f201e258d98d0274714063c97d4b'


def native(scene,p,resolution,method,cell):
    start=time.perf_counter()
    counts=[round(size*resolution) for size in cell]
    axes=[(np.arange(n)+.5-n/2)/resolution for n in counts]
    candidates=analytic_mask(p,*axes)
    clad=p['cladding_index']**2;contrast=p['material']['n']**2-clad
    binary=np.ascontiguousarray(clad+contrast*candidates.transpose(2,1,0))
    def lookup(v):
        i=math.floor(v.x*resolution+counts[0]/2+1e-10)
        j=math.floor(v.y*resolution+counts[1]/2+1e-10)
        k=math.floor(v.z*resolution+counts[2]/2+1e-10)
        return float(binary[i,j,k]) if 0<=i<counts[0] and 0<=j<counts[1] and 0<=k<counts[2] else clad
    if method=='production-staircase':
        args={'epsilon_func':lookup,'eps_averaging':False}
    else:
        material=mp.Medium(epsilon=clad+contrast);geometry=[]
        for obj in scene['objects']:
            x,y,z=[obj['position'][a] for a in 'xyz'];L=obj['size']['z']
            if obj['kind']=='box':
                geometry.append(mp.Block(size=mp.Vector3(*(obj['size'][a] for a in 'xyz')),center=mp.Vector3(x,y,z),material=material))
            else:
                base=[mp.Vector3(x+v['x'],y+v['y'],z-L/2) for v in obj['vertices']]
                geometry.append(mp.Prism(vertices=base,height=L,material=material))
        args={'geometry':geometry,'default_material':mp.Medium(epsilon=clad),'eps_averaging':True}
    sim=mp.Simulation(cell_size=mp.Vector3(*cell),resolution=resolution,dimensions=3,**args)
    try:
        sim.init_sim();vol=mp.Volume(center=mp.Vector3(),size=mp.Vector3(*cell))
        x,y,z,_=sim.get_array_metadata(vol=vol)
        native_epsilon=sim.get_array(component=mp.Dielectric,vol=vol).transpose(2,1,0)
        exact=analytic_mask(p,x,y,z);ideal=clad+contrast*exact
        l1=np.sum(np.abs(native_epsilon-ideal))/(contrast*np.sum(exact))
        discrete=float(np.count_nonzero(candidates)/resolution**3)
        integrated=float(np.sum(native_epsilon-clad)/(contrast*resolution**3))
        return {'method':method,'resolution_per_um':resolution,'grid_xyz':counts,'one_core_seconds':time.perf_counter()-start,
                'native_sample_count':int(native_epsilon.size),'binary_occupied_volume_um3':discrete,'native_contrast_integral_um3':integrated,
                'native_epsilon_L1_over_occupied_contrast':float(l1),'native_material_gate_pass':bool(l1<=.09),
                'native_epsilon_sha256':hashlib.sha256(np.asarray(native_epsilon,dtype='<f8').tobytes()).hexdigest()}
    finally:sim.reset_meep()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--state',required=True,type=Path);ap.add_argument('--output',required=True,type=Path);a=ap.parse_args()
    if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()!=EXPECTED:raise ValueError('Changed material protocol')
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))});mp.verbosity(0)
    if os.environ.get('OMP_THREAD_LIMIT')!='1':raise ValueError('Launch with OMP_THREAD_LIMIT=1.')
    p=json.loads((a.state/'a15-r24.json').read_bytes());scene=json.loads((a.state/'geometry-a15.json').read_bytes())
    exact=p['profile']['retained_volume_um3'];rows=[]
    for resolution in (48,64):
        for method in ('production-staircase','exact-native-prism'):
            row=native(scene,p['recipe'],resolution,method,[2,.75,2.25])
            err=row['binary_occupied_volume_um3']/exact-1
            row.update(binary_signed_relative_volume_error=err,binary_volume_gate_pass=bool(abs(err)<=.08))
            rows.append(row);print(method,resolution,row['native_epsilon_L1_over_occupied_contrast'],flush=True)
    report={'schema':'isophotonix-etched-material-supplement','version':1,'protocol_sha256':EXPECTED,'meep_version':mp.__version__,
            'geometry_sha256':p['profile']['geometry_sha256'],'analytical_volume_um3':exact,'timesteps':0,
            'rows':rows,'scope':'Dielectric initialization in a small padded cell. Only the staircase route is the production field model.'}
    with a.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
