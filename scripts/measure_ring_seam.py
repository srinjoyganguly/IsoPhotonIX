"""Isolate the west continuation change at seven fixed parallel receivers."""
import argparse
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import numpy as np

if __package__:
    from scripts import measure_ring_single as single
else:
    import measure_ring_single as single

box,arm = single.box,single.arm
PLAN = single.RULE.with_name("ring-seam-protocol.json")
ROLES = ("straight","open",single.ROLE)
OFFSETS = np.arange(-3,4)/4


def receivers(main,role):
    grid = box.receivers(main,"loaded")
    xyz = grid["xyz_grid"]
    xyz[:] = xyz[-1].copy()
    xyz[...,1] += OFFSETS[:,None,None]*main["resolution"]
    grid["axes"][:] = (0,2)
    for off in box.obs.OFFSETS:
        indices,w = box.obs.stencil(xyz,main["shape"],off)
        np.testing.assert_allclose(w.sum(-1),1,rtol=0,atol=2e-7)
        for q,n in zip(np.unravel_index(indices[w>0],main["shape"]),main["shape"],strict=True):
            if w.min()<0 or q.min()<main["pml"] or q.max()>=n-main["pml"]:
                raise ValueError("Invalid translated seam support")
    return grid


def identity(parent):
    return dict(single=single.identity(parent),plan=box.obs.sha(PLAN),worker=box.obs.sha(__file__))


def inherited(name):
    def call(*args):
        return getattr(single if args[-1]==single.ROLE else arm,name)(*args)
    return call


def bind(function):
    scope = dict(vars(arm),__file__=__file__,ROLES=ROLES,geometry=inherited("geometry"),
                 install=inherited("install"),identity=identity,receivers=receivers)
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
        observer=FunctionType(box.observer.__code__,dict(vars(box),AXES=((0,2),)*7))
        with patch.object(box.obs,"make_observer",observer):
            bind(arm.worker)(a.data,int(m),role,float(reserve),a.dry)
    elif a.dry:
        bind(arm.campaign)(a.data.resolve(),True)
    else:
        from scripts import repeat_ring_single as monitor
        with patch.object(monitor.stage,"bind",bind):
            monitor.repeat(a.data.resolve())
