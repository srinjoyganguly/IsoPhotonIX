"""Run the frozen west box after removing only the upper straight guide."""
import argparse
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import numpy as np

if __package__:
    from scripts import measure_ring_box as box
else:
    import measure_ring_box as box

arm = box.arm
ROLE = "lower-only"
RULE = box.RULE.with_name("ring-single-protocol.json")
# Independent CPU preflight of the full float32 tensor before either launch.
SINGLE = {
    24: ("f65e88fc17c6491c59ea48802090560ce27e5963449fe896efb106329439655a",[17040,18744,14200]),
    28: ("2b42e96f3395e26c51ab2c356074f9db572d11b9157f1ae7f4d99ea98d38e71f",[23904,23904,27888]),
}


def geometry(main,role):
    if role=="open":  # inherited conservative reserve uses the original open box
        return arm.geometry(main,role)
    if role!=ROLE:
        raise ValueError("Unregistered intervention")
    return dict(arm.geometry(main,"loaded"),buses_y_um=[-main["bus_y_um"]])


def receivers(main,role):
    if role!=ROLE:
        raise ValueError("Unexpected receiver")
    return box.receivers(main,"loaded")


def identity(parent):
    return dict(box=box.provenance(parent),worker=box.obs.sha(__file__),protocol=box.obs.sha(RULE))


def rebuild(build,solver,g):
    """Generate S separately, including Ez's vertical series averaging."""
    disk = solver.disk_fractions
    def lower(x,y,dx,radius,width,bus,reference,interface):
        if interface!="exact-area":
            raise ValueError("Expected exact area")
        overlap = np.minimum(y+dx/2,-bus+width/2)-np.maximum(y-dx/2,-bus-width/2)
        f = np.broadcast_to(np.maximum(overlap,0)/dx,(len(x),len(y)))
        if not reference:
            f = f+disk(x,y,dx,radius+width/2)-disk(x,y,dx,radius-width/2)
        return np.clip(f,0,1)
    eps = solver.permittivity
    local = FunctionType(eps.__code__,dict(eps.__globals__,lateral_fraction=lower),
                         eps.__name__,eps.__defaults__)
    return build(g,False,disk,lower,local)


def remove_bus(inv,links,g):
    """Replace upper strip rows with adjacent bare stack. Verify every changed site."""
    nx,ny,nz = g["shape"]
    m = g["resolution"]
    counts = []
    for i in range(3):
        y = np.arange(ny)-ny/2+.5*(i==1)
        z = np.arange(nz)-nz/2+.5*(i==2)-g["vertical_center_shift_cells"]
        rows = np.flatnonzero(abs(y-m*g["bus_y_um"])<m*g["width_um"]/2+.5)
        slab = abs(z)<m*g["height_um"]/2+.5
        a,b = rows[0],rows[-1]+1
        if a<=ny//2 or b>=ny-g["pml"]:
            raise ValueError("Intervention overlaps lower half or y absorber")
        # Links are stored at Ex(j), terminating at Ey(j+sy). Ez has no links.
        if i<2:
            for edge,sy in zip(links,(0,0,-1,-1),strict=True):
                offset = sy if i==1 else 0
                if np.any(edge[:,a-offset:b-offset]):
                    raise ValueError("Intervention changes a curved link endpoint")
        old = inv[4*i,:,a:b]
        background = inv[4*i,:,b:b+1]
        if not np.all((old!=background)==slab) or not np.all(old<=background):
            raise ValueError("Wrong upper strip footprint")
        old[:] = background
        counts.append(int(nx*len(rows)*slab.sum()))
    return counts


def install(solver,main,g,native,role):
    # Only in the short-lived frozen worker. Read the parent's certificate before
    # touching its in-memory diagonals and retain every curved link byte for byte.
    from scripts import ring_wall_tensor as wall, native_ring_matched_wall as matched
    build,certify = wall.wall_inverse,matched.certified_links
    pending = {}
    def material(spec,ref,disk,strip,eps):
        if ref or spec!=geometry(main,role) or pending:
            raise ValueError("Wrong material request")
        inv = build(main,False,disk,strip,eps)
        parent = solver.fingerprint(inv)
        if parent!=native["material_sha256"]:
            raise ValueError("Unmatched parent material")
        links,info = certify(main,inv,disk,strip,solver.fingerprint)
        if solver.fingerprint(links)!=native["reciprocal_operator"]["links_sha256"]:
            raise ValueError("Changed signed operator")
        counts = remove_bus(inv,links,g)
        digest = solver.fingerprint(inv)
        if (digest,counts)!=SINGLE[g["resolution"]] or digest==parent:
            raise ValueError("Unregistered single-bus tensor")
        if digest!=solver.fingerprint(rebuild(build,solver,main)):
            raise ValueError("Independent lower-only tensor differs")
        proof = dict(original=parent,single=digest,changed=counts)
        print("Verified upper bus removal",proof,flush=True)
        pending.update(tensor=digest,result=(links,dict(info,intervention=proof)))
        return inv
    def operator(spec,inv,*args):
        if spec!=g or solver.fingerprint(inv)!=pending["tensor"]:
            raise ValueError("Unverified lower-only material")
        return pending.pop("result")
    wall.wall_inverse,matched.certified_links = material,operator


def bind(function):
    scope = dict(vars(arm),__file__=__file__,ROLES=(ROLE,),geometry=geometry,install=install,
                 identity=identity,receivers=receivers)
    def local(f):
        return FunctionType(f.__code__,scope,f.__name__,f.__defaults__,f.__closure__)
    scope["validate"] = local(arm.validate)
    return local(function)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--worker",nargs=3)
    parser.add_argument("--dry",action="store_true")
    a = parser.parse_args()
    if a.worker:
        m,role,reserve = a.worker
        if role!=ROLE or m not in ("24","28"):
            raise ValueError("Unregistered stage")
        with patch.object(box.obs,"make_observer",box.observer):
            bind(arm.worker)(a.data,int(m),role,float(reserve),a.dry)
    else:
        bind(arm.campaign)(a.data.resolve(),a.dry)
