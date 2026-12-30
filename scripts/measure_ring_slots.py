"""Localise early west sensitivity on a fixed, lower-bus Maxwell grid."""
import argparse
import json
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import numpy as np

if __package__:
    from scripts import measure_ring_seam as seam
else:
    import measure_ring_seam as seam

arm, single, box = seam.arm, seam.single, seam.box
PLAN = seam.PLAN.with_name("ring-slots-protocol.json")
PINS = PLAN.with_name("ring-slots-pins.json")
ROLES = tuple(f"{leg}-{width}" for width in (250,500) for leg in ("west","east","both"))


def geometry(main,role):
    if role=="open":
        return arm.geometry(main,role)
    if role not in ROLES:
        raise ValueError("Unregistered slot")
    return single.geometry(main,single.ROLE)


def masks(g,role):
    """Half-open intervals in Yee coordinates, independent of the vertical index."""
    leg,width = role.split("-")
    nx,ny,_ = g["shape"]
    m = g["resolution"]
    if role not in ROLES or int(width)*m%1000:
        raise ValueError("Incommensurate slot")
    out = []
    for i in range(3):
        x = np.arange(nx)-nx/2+.5*(i==0)-g["ring_x_shift_cells"]
        y = np.arange(ny)-ny/2+.5*(i==1)
        upper = (y>=2*m)&(y<2*m+int(width)*m//1000)
        # |x| <= 1 um is bare in this band. Keep the two slots disjoint.
        side = ((x < -m)&(leg!="east")) | ((x > m)&(leg!="west"))
        out.append(side[:,None]&upper[None,:])
    return out


def restrict(g,inv,links,role,offsets):
    """Direct sum of the retained principal submatrix and bare stack diagonals."""
    remove = masks(g,role)
    nx,ny,_ = g["shape"]
    pml = g["pml"]
    diagonals,edges = [],[]
    for i,drop in enumerate(remove):
        diagonal = inv[4*i]
        x,y = np.nonzero(drop)
        stack = diagonal[nx//2,ny//2].copy()
        if not np.array_equal(diagonal[0,ny//2],stack):
            raise ValueError("Inconsistent bare stack")
        old = diagonal[x,y]
        changed = np.any(old!=stack,axis=1)
        if (not changed.any() or min(x[changed])<pml or max(x[changed])>=nx-pml
                or min(y)<pml or max(y)>=ny-pml or np.any(old>stack+2e-6)):
            raise ValueError("Wrong slot footprint")
        diagonal[x,y] = stack
        diagonals.append(int(np.count_nonzero(old!=stack)))
        if i<2:
            inv[(1,3)[i],x,y] = 0.
    for edge,(dx,dy) in zip(links,offsets,strict=True):
        drop = remove[0]|np.roll(remove[1],(-dx,-dy),axis=(0,1))
        x,y,z = np.nonzero(edge)
        if np.any((x+dx>=nx)|(y+dy<0)|(x+dx<0)|(y+dy>=ny)):
            raise ValueError("Nonzero wrapping link")
        keep = ~(remove[0][x,y]|remove[1][x+dx,y+dy])
        np.testing.assert_array_equal(drop[x,y],~keep)
        original = edge[x,y,z]
        edge[drop] = 0.
        np.testing.assert_array_equal(edge[x,y,z],np.where(keep,original,0.))
        edges.append(int((~keep).sum()))
    if not min(edges):
        raise ValueError("No coupling edges at slot")
    return dict(diagonals=diagonals,edges=edges)


def install(solver,main,g,native,role):
    from scripts import ring_wall_tensor as wall, native_ring_matched_wall as matched
    from scripts.reciprocal_ring_wall import OFFSETS
    single.install(solver,main,g,native,single.ROLE)
    build,certify = wall.wall_inverse,matched.certified_links
    pending = {}
    def material(spec,ref,disk,strip,eps):
        inv = build(spec,ref,disk,strip,eps)
        links,control = certify(spec,inv,disk,strip,solver.fingerprint)
        proof = restrict(g,inv,links,role,OFFSETS)
        proof.update(material=solver.fingerprint(inv),links=solver.fingerprint(links))
        key = f"r{g['resolution']}-{role}"
        if not preflight:
            pins = json.loads(PINS.read_bytes())
            if (pins["protocol"]!=box.obs.sha(PLAN) or pins["worker"]!=box.obs.sha(__file__)
                    or pins[key]!=proof):
                raise ValueError("Mismatched slot preflight")
        print("Slot",key,json.dumps(proof),flush=True)
        pending.update(proof=proof,result=(links,dict(parent=control,slot=proof)))
        return inv
    def operator(spec,inv,*args):
        if spec!=g or solver.fingerprint(inv)!=pending["proof"]["material"]:
            raise ValueError("Changed slot")
        return pending.pop("result")
    wall.wall_inverse,matched.certified_links = material,operator


def identity(parent):
    return dict(seam=seam.identity(parent),worker=box.obs.sha(__file__),protocol=box.obs.sha(PLAN),
                preflight=box.obs.sha(PINS))


def bind(function):
    scope = dict(vars(arm),__file__=__file__,ROLES=ROLES,geometry=geometry,
                 install=install,identity=identity,receivers=seam.receivers)
    def local(f):
        return FunctionType(f.__code__,scope,f.__name__,f.__defaults__,f.__closure__)
    scope["validate"]=local(arm.validate)
    return local(function)


preflight = False
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--worker",nargs=3)
    p.add_argument("--dry",action="store_true")
    a=p.parse_args()
    preflight = a.dry
    if a.worker:
        m,role,reserve=a.worker
        if role not in ROLES or m not in ("24","28"):
            raise ValueError("Unexpected stage")
        observer=FunctionType(box.observer.__code__,dict(vars(box),AXES=((0,2),)*7))
        with patch.object(box.obs,"make_observer",observer):
            bind(arm.worker)(a.data,int(m),role,float(reserve),a.dry)
    elif a.dry:
        bind(arm.campaign)(a.data.resolve(),True)
    else:
        from scripts import repeat_ring_single as monitor
        with patch.object(monitor.stage,"bind",bind):
            monitor.repeat(a.data.resolve())
