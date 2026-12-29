"""CPU finite volumes for steady and transient 3D heat flow.

python -m scripts.heat_volume INPUT.npz OUTPUT.npz
Input arrays use the solve parameter names. q_w_m3 fixes the (x,y,z) shape.
Lengths start at zero. Material properties and initial temperature can be
scalars or matching volumes. bath_k and h_w_m2k follow x-,x+,y-,y+,z-,z+.
Contact 0 insulates, +inf fixes the face temperature. Flux is outward watts.
The first temperature is the initial field. Step powers use end-of-step flux.
Requires SciPy. Sparse direct solves and full histories suit small volumes.
"""
from pathlib import Path
import sys

import numpy as np


def solve(size_um,q_w_m3,k_w_mk,c_j_m3k,initial_k,bath_k,h_w_m2k,dt_s=1.,steps=0):
    from scipy.sparse import coo_matrix,diags
    from scipy.sparse.linalg import factorized,spsolve

    def array(a):
        x=np.asarray(a)
        if x.dtype.kind not in "iuf":
            raise ValueError("Expected real numeric arrays")
        return x.astype(float)
    q=array(q_w_m3)
    shape=q.shape
    size,bath,h,dt=map(array,(size_um,bath_k,h_w_m2k,dt_s))
    if (q.ndim!=3 or not q.size or size.shape!=(3,) or bath.shape!=(6,) or h.shape!=(6,)
            or dt.ndim or not np.isfinite(dt) or dt<=0 or np.asarray(steps).ndim
            or np.asarray(steps).dtype.kind not in "iu" or steps<0 or not np.all(h>=0)
            or not np.any(h>0) or not np.isfinite(q).all() or q.min()<0):
        raise ValueError("Check 3D source, faces, times and at least one thermal contact")
    steps=int(steps)
    k,c,t=[np.broadcast_to(array(v),shape).ravel() for v in (k_w_mk,c_j_m3k,initial_k)]
    if any(not np.isfinite(v).all() or v.min()<=0 for v in (size,bath,k,c,t)):
        raise ValueError("Expected positive finite material, length and temperature")
    spacing=size*1e-6/shape
    volume=np.prod(spacing)
    ref=t.mean()
    grid=np.arange(q.size).reshape(shape)
    rhs=q.ravel()*volume
    data=dict(source_w=rhs.sum(),time_s=np.arange(steps+1)*dt)
    edges,faces=[],[]
    conductance=np.zeros_like(rhs)
    for axis,d in enumerate(spacing):
        data["xyz"[axis]+"_um"]=(np.arange(shape[axis])+.5)*d*1e6
        area=volume/d
        ids=grid.swapaxes(0,axis)
        a,b=ids[:-1].ravel(),ids[1:].ravel()
        edges.append((a,b,2*area/d/(1/k[a]+1/k[b])))
        for i in (ids[0].ravel(),ids[-1].ravel()):
            j=len(faces)
            g=area/(d/(2*k[i])+1/h[j]) if h[j] else np.zeros(len(i))
            conductance[i]+=g
            rhs[i]+=g*(bath[j]-ref)
            faces.append((i,g,bath[j]-ref))
    a,b,g=map(np.concatenate,zip(*edges))
    op=coo_matrix((-g,(a,b)),shape=(q.size,)*2).tocsc()
    op+=op.T
    op+=diags(conductance-np.asarray(op.sum(axis=1)).ravel())

    def out(x):
        return np.array([v@(x[i]-b) for i,v,b in faces])

    steady=spsolve(op,rhs)
    cap=c*volume/dt
    advance=factorized((op+diags(cap)).tocsc()) if steps else None
    fields=np.empty((steps+1,q.size))
    fields[0]=t-ref
    flux,storage=np.empty((steps,6)),np.empty(steps)
    for j in range(steps):
        fields[j+1]=advance(rhs+cap*fields[j])
        flux[j]=out(fields[j+1])
        storage[j]=cap@(fields[j+1]-fields[j])
    data.update(steady_k=steady.reshape(shape)+ref,steady_outward_w=out(steady),
                temperature_k=fields.reshape((steps+1,*shape))+ref,outward_w=flux,storage_w=storage)
    if any(not np.all(np.isfinite(x)) for x in data.values()):
        raise ValueError("Nonfinite thermal result")
    return data


if __name__=="__main__":
    _,src,dst=sys.argv
    with np.load(src,allow_pickle=False) as inp:
        result=solve(**inp)
    with Path(dst).open("xb") as output:
        np.savez_compressed(output,**result)
