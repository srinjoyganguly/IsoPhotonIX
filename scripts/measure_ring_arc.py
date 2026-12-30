"""Crop the +y boundary of the registered annulus without moving a west cut."""
import argparse
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import numpy as np

if __package__:
    from scripts import measure_ring_seam as seam
else:
    import measure_ring_seam as seam

arm, box = seam.arm, seam.box
PLAN = seam.PLAN.with_name("ring-arc-protocol.json")
ROLES = tuple(f"{depth}-{kind}" for depth in ("near","far") for kind in ("straight","arc"))
CUTS = (0,3,6)


def geometry(main,role):
    if role=="open":  # original observer reserve, always based on the larger grid
        return arm.geometry(main,role)
    if role not in ROLES:
        raise ValueError("Unregistered case")
    g = arm.geometry(main,"open")
    x,y,z = main["shape"]
    m = main["resolution"]
    n = y//2 + (3*m//2 if role.startswith("near") else 2*m) + g["pml"]
    if (n-y//2)/m >= main["bus_y_um"]-main["width_um"]/2-1/m:
        raise ValueError("Upper bus overlaps retained lattice")
    return dict(g,shape=[x,n,z],buses_y_um=[-main["bus_y_um"]],ring_origin_y=y//2)


def receivers(main,role):
    grid = seam.receivers(main,"open")
    g = geometry(main,role)
    for k in ("xyz_grid","axes"):
        grid[k] = grid[k][list(CUTS)]
    shape = g["shape"]
    for off in box.obs.OFFSETS:
        ids,w = box.obs.stencil(grid["xyz_grid"],shape,off)
        np.testing.assert_allclose(w.sum(-1),1,rtol=0,atol=2e-7)
        for j,n in zip(np.unravel_index(ids[w>0],shape),shape,strict=True):
            if w.min()<0 or j.min()<g["pml"] or j.max()>=n-g["pml"]:
                raise ValueError("Absorber intersects receiver stencil")
    return grid


def install(solver,main,g,native,role):
    from scripts import ring_wall_tensor as wall, native_ring_matched_wall as matched
    from scripts.reciprocal_ring_wall import OFFSETS
    build,certify = wall.wall_inverse,matched.certified_links
    n = g["shape"][1]
    pending = {}
    def material(spec,ref,disk,strip,eps):
        if spec!=g or ref!=role.endswith("straight") or pending:
            raise ValueError("Different arc or repeated material")
        full = build(main,ref,disk,strip,eps)
        cropped = full[:,:,:n].copy()
        if not ref:
            before = solver.fingerprint(full)
            if before!=native["material_sha256"]:
                raise ValueError("Parent inverse differs")
            links,_ = certify(main,full,disk,strip,solver.fingerprint)
            source = solver.fingerprint(links)
            if source!=native["reciprocal_operator"]["links_sha256"]:
                raise ValueError("Parent links differ")
            part = links[:,:,:n].copy()
            for v,(dx,dy) in zip(part,OFFSETS,strict=True):
                x,y,_ = np.nonzero(v)
                if not len(x) or min(x+dx)<0 or max(x+dx)>=v.shape[0] or min(y+dy)<0 or max(y+dy)>=n:
                    raise ValueError("Linked edge outside retained domain")
            pending.update(inverse=solver.fingerprint(cropped),result=(part,dict(parent=before,source_links=source)))
        return cropped
    def operator(spec,inv,*args):
        if spec!=g or solver.fingerprint(inv)!=pending["inverse"]:
            raise ValueError("Changed cropped material")
        return pending.pop("result")
    wall.wall_inverse,matched.certified_links = material,operator


def identity(parent):
    return dict(seam=seam.identity(parent),worker=box.obs.sha(__file__),protocol=box.obs.sha(PLAN))


def bind(function):
    scope = dict(vars(arm),__file__=__file__,ROLES=ROLES,geometry=geometry,
                 install=install,identity=identity,receivers=receivers)
    def local(f):
        return FunctionType(f.__code__,scope,f.__name__,f.__defaults__,f.__closure__)
    scope["validate"]=local(arm.validate)
    return local(function)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--worker",nargs=3)
    p.add_argument("--dry",action="store_true")
    a=p.parse_args()
    if a.worker:
        m,role,reserve=a.worker
        if role not in ROLES or m not in ("24","28"):
            raise ValueError("Unexpected stage")
        observer=FunctionType(box.observer.__code__,dict(vars(box),AXES=((0,2),)*3))
        with patch.object(box.obs,"make_observer",observer):
            bind(arm.worker)(a.data,int(m),role,float(reserve),a.dry)
    elif a.dry:
        bind(arm.campaign)(a.data.resolve(),True)
    else:
        from scripts import repeat_ring_single as monitor
        with patch.object(monitor.stage,"bind",bind):
            monitor.repeat(a.data.resolve())
