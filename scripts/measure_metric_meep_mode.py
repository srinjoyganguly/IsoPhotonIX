"""Sample the native MPB strip-mode E/H on the actual finite-device Meep field quadrature."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.measure_metric_compact_meep import BOUND, Y_PORT, Z_PORT, WAVE, mid, pieces, point, sha


def native_basis(path, res):
    import meep as mp
    if len(os.sched_getaffinity(0))!=1 or os.environ.get('OMP_NUM_THREADS')!='1':
        raise ValueError('Use one explicitly allocated native CPU core.')
    mp.verbosity(0)
    meta=path/f'meep-compact-r{res}-device.json';raw=meta.with_suffix('.npz');state=json.loads(meta.read_bytes())
    if state['raw_sha256']!=sha(raw) or state['mesh_cells_um']!=res:raise ValueError('Mismatched measured strip.')
    with np.load(raw,allow_pickle=False) as data:
        x=float(data['port_x'][0]);y,z=data['port_y'],data['port_z'];weight=data['port_weight']
    sim=mp.Simulation(cell_size=mp.Vector3(*(BOUND[1]-BOUND[0])),resolution=res,geometry=pieces(mp),
                      boundary_layers=[mp.PML(.667)],symmetries=[mp.Mirror(mp.Y,phase=-1)],eps_averaging=True)
    volume=mp.Volume(center=point(mp,x,0,mid(Z_PORT)),size=mp.Vector3(0,np.ptp(Y_PORT),np.ptp(Z_PORT)))
    sim.init_sim()
    fields=[];idx=[];velocity=[];scales=[];edge_fraction=[]
    points=[[point(mp,x,v,w) for w in z] for v in y]
    center=(np.argmin(abs(y)),np.argmin(abs(z-.13)))
    for wave in WAVE:
        m=sim.get_eigenmode(1/wave,mp.X,volume,1,mp.Vector3(),parity=mp.ODD_Y,resolution=res,eigensolver_tol=1e-9)
        f=np.array([[[m.amplitude(p,ax) for p in line] for line in points] for ax in (mp.Ex,mp.Ey,mp.Ez,mp.Hx,mp.Hy,mp.Hz)])
        e0=f[1,*center];f*=np.exp(-1j*np.angle(e0))
        if abs(e0)<.3*np.max(abs(f[1])):raise ValueError('The native fundamental anchor is unresolved.')
        power=.5*np.real(np.sum(weight*(f[1]*f[5].conj()-f[2]*f[4].conj())))
        n=m.k.x*wave
        if not (power>0 and m.group_velocity>0 and 1.44<n<3.47):raise ValueError('An unguided or reversed MPB mode was selected.')
        fields.append(f/np.sqrt(power));idx.append(n);velocity.append(m.group_velocity);scales.append(power)
        density=weight*abs(f[1])**2;edge=density.copy();edge[2:-2,2:-2]=0
        edge_fraction.append(float(edge.sum()/density.sum()))
    dest=path/f'meep-compact-r{res}-native-mode.npz'
    with dest.open('xb') as out:
        np.savez_compressed(out,fields=fields,effective_index=idx,group_velocity=velocity,weight=weight,
                            edge_ey_power_fraction=edge_fraction,pre_normalization_power=scales,y_um=y,z_um=z,
                            x_um=x,wavelength_um=WAVE,device_sha256=state['raw_sha256'])
    sim.reset_meep()
    print(res,idx,velocity,edge_fraction,sha(dest),flush=True)
    return dest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--resolution',type=int,choices=(18,24),required=True);args=parser.parse_args()
    native_basis(args.data,args.resolution)
