"""Direct material-only MPB samples of rectangular-strip inverse dielectric under transverse-axis exchange."""
import argparse
import hashlib
import json
from pathlib import Path

import meep as mp
from meep import mpb
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'docs/verification/strip-vector-inverse-tensor-protocol.json'
DIGEST='68b8357d181d337424762b4b6cf92f0d6d7e4eefb5284ae0cf803f8a42a5d5da'
EC=12.075663669334666
EB=2.1249983698346497


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def native(resolution,width,height):
    solver=mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0,3,3)),
                          geometry=[mp.Block(size=mp.Vector3(mp.inf,width,height),material=mp.Medium(epsilon=EC))],
                          default_material=mp.Medium(epsilon=EB),num_bands=1,resolution=resolution,
                          mesh_size=3,deterministic=True,tolerance=1e-10)
    solver.init_params(mp.NO_PARITY,True)
    return solver


def tensors(solver,yz):
    return np.array([solver.get_epsilon_inverse_tensor_point(mp.Vector3(0,float(y),float(z))).__array__() for y,z in yz])


def encode(array):
    return np.stack((array.real,array.imag),axis=-1).tolist()


def run(state,out):
    if sha(PROTOCOL)!=DIGEST:raise ValueError('Interface tensor registration changed.')
    samples={};mp.verbosity(0)
    path=state/'native-tensor';path.mkdir(exist_ok=True)
    for r in (48,160):
        solver=native(r,.5,.22);swapped=native(r,.22,.5)
        eps=np.asarray(solver.get_epsilon()).squeeze();eps_rot=np.asarray(swapped.get_epsilon()).squeeze()
        y=3.*(np.arange(eps.shape[0])/eps.shape[0]-.5);z=3.*(np.arange(eps.shape[1])/eps.shape[1]-.5)
        interface=(abs(eps-EC)>1e-7)&(abs(eps-EB)>1e-7)
        selected=np.zeros(interface.shape,bool)
        for dy in (-1,0,1):
            for dz in (-1,0,1):selected|=np.roll(interface,(dy,dz),axis=(0,1))
        selected[eps.shape[0]//2,eps.shape[1]//2]=True; selected[1,1]=True
        iy,iz=np.where(selected);yz=np.column_stack((y[iy],z[iz]))
        first=tensors(solver,yz);other=tensors(swapped,yz[:,::-1])
        permutation=[0,2,1];both=other[:,permutation,:][:,:,permutation]
        err=abs(first-both)
        herm=max(float(abs(a-a.conj().transpose(0,2,1)).max()) for a in (first,other))
        eig=np.concatenate([np.linalg.eigvalsh(a) for a in (first,other)])
        id_matrix=np.eye(3)
        center_selected=(iy==eps.shape[0]//2)&(iz==eps.shape[1]//2)
        far=(iy==1)&(iz==1)
        core_diff=max(float(abs(a[center_selected]-id_matrix/EC).max()) for a in (first,both))
        clad_diff=max(float(abs(a[far]-id_matrix/EB).max()) for a in (first,both))
        peakidx=int(np.argmax(np.max(err,axis=(1,2))))
        dest=path/f'r{r}.npz'
        with dest.open('xb') as f:np.savez_compressed(f,yz_um=yz,original=first,swapped=other,swapped_back=both)
        samples[str(r)]={'points':len(yz),'nonbulk_scalar_nodes':int(interface.sum()),'cells_above_1e-8':int(np.sum(err.max(axis=(1,2))>1e-8)),
                       'max_abs_error':float(err.max()),'rms_error':float(np.sqrt(np.mean(err**2))),
                       'relative_L2':float(np.linalg.norm(first-both)/np.linalg.norm(first)),
                       'max_by_component':np.max(err,axis=0).tolist(),'worst_yz_um':yz[peakidx].tolist(),
                       'worst_original_re_im':encode(first[peakidx]),'worst_swapped_back_re_im':encode(both[peakidx]),
                       'hermitian_max_error':herm,'min_tensor_eigenvalue':float(eig.min()),'max_tensor_eigenvalue':float(eig.max()),
                       'center_absolute_error':core_diff,'clad_absolute_error':clad_diff,'scalar_transpose_error':float(abs(eps-eps_rot.T).max()),
                       'checks':{'hermitian':herm<=1e-12,'positive_definite':bool(np.min(eig)>0),
                                 'bulk':max(core_diff,clad_diff)<1e-10,'tensor_covariant_at_1e-8':float(err.max())<=1e-8},
                       'raw_sha256':sha(dest)}
    with out.open('x') as f:json.dump({'schema':'isophotonix-mpb-strip-tensor-covariance','version':1,'preregistration_sha256':DIGEST,'mpb_version':'.'.join(map(str,mpb.__version__)),'cases':samples},f,indent=2,allow_nan=False);f.write('\n')
    print({key:(v['points'],v['cells_above_1e-8'],v['max_abs_error'],v['checks']) for key,v in samples.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();run(args.state,args.output)
