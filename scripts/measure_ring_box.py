"""Extend the original ring experiment with a six-sided receiver around the west seam."""
import argparse
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import numpy as np

if __package__:
    from scripts import measure_ring_arm as arm
else:
    import measure_ring_arm as arm

obs = arm.obs
RULE = arm.PROTOCOL.with_name("ring-box-protocol.json")
ROLES = ("straight", "open", "loaded")
# Each transverse pair is right handed with the indicated outward normal.
AXES = ((2,1),(1,2),(0,2),(2,0),(1,0),(0,1),(0,2))


def receivers(main, role):
    g = arm.geometry(main, role)
    m = g["resolution"]
    n = round(1.75*m)
    centre = np.array(g["shape"])/2 + [.5-3.1*m, 0, .5]
    t = np.arange(n)+.5-n/2
    xyz = np.zeros((7,n,n,3))+centre
    for face,(i,j) in enumerate(AXES[:6]):
        xyz[face,:,:,face//2] += (1 if face%2 else -1)*n/2
        xyz[face,:,:,i] += t[:,None]
        xyz[face,:,:,j] += t[None,:]
    old = arm.bend.aperture(main,"loaded")
    crop = []
    for axis,key in ((0,"u_um"),(2,"z_um")):
        original = old[key]*m-(.5 if axis==2 else 0)
        start = round(original[0]-t[0])
        v = np.arange(n)+original[0]-start
        if not 0 <= start <= n-len(original):
            raise ValueError("Original receiver does not fit")
        stop = start+len(original)
        np.testing.assert_allclose(v[start:stop],original,atol=1e-12,rtol=0)
        crop.append((start,stop))
        xyz[6,:,:,axis] += v[:,None] if axis==0 else v[None,:]
    for off in obs.OFFSETS:
        indices,w = obs.stencil(xyz, g["shape"], off)
        if w.min()<0 or not np.allclose(w.sum(-1),1,atol=2e-7,rtol=0):
            raise ValueError("Bad staggered weights")
        for a,size in zip(np.unravel_index(indices[w>0],g["shape"]),g["shape"],strict=True):
            if a.min()<g["pml"] or a.max()>=size-g["pml"]:
                raise ValueError("Receiver in absorber")
    return dict(xyz_grid=xyz, crop=np.array(crop), axes=np.array(AXES))


def observer(grid, g, jnp):
    # Capture the same four components as the original, rotating the local axes.
    stencils = [tuple(map(jnp.asarray,obs.stencil(grid["xyz_grid"],g["shape"],off))) for off in obs.OFFSETS]
    def read(new,old):
        def field(a,k):
            index,weight = stencils[k]
            return (a[k%3].reshape(-1)[index]*weight).sum(-1)
        e = [field(new.E,k) for k in range(3)]
        h = [.5*(field(new.H,k)+field(old.H,k)) for k in range(3,6)]
        return jnp.stack([jnp.stack([e[i][k],e[j][k],h[i][k],h[j][k]])
                          for k,(i,j) in enumerate(AXES)])
    return read


def provenance(parent):
    return dict(parent=arm.identity(parent), extension=obs.sha(__file__), protocol=obs.sha(RULE))


def execute(data, worker=None, dry=False):
    # The original campaign invokes its own script in the frozen tree. Bind only
    # that entry point and its local receiver functions, preserving the stepper.
    local = dict(vars(arm), __file__=__file__, ROLES=ROLES, identity=provenance, receivers=receivers)
    def bind(f):
        return FunctionType(f.__code__,local,f.__name__,f.__defaults__,f.__closure__)
    local["validate"] = bind(arm.validate)
    if worker:
        m,role,reserve = worker
        if role not in ROLES:
            raise ValueError("Unregistered role")
        with patch.object(obs,"make_observer",observer):
            bind(arm.worker)(data,int(m),role,float(reserve),dry)
    else:
        bind(arm.campaign)(data.resolve(),dry)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--worker",nargs=3)
    p.add_argument("--dry",action="store_true")
    a=p.parse_args()
    execute(a.data,a.worker,a.dry)
