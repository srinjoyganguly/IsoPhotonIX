"""Double lateral sampling on the two failed directions. Never adjust the raw test."""
import gzip
import hashlib
import json
from pathlib import Path
import os
import resource
import sys
from itertools import product

import numpy as np
from scripts import review_slide01 as old
from scripts.ring_slide01 import check, digest

s=old.run
BASE=Path("datasets/ring-slide01")
OUT=Path("datasets/slide16")
CASES={s.name(v):v for v in product((24,28),range(2),range(2),range(3),range(1,16,2))}


def inputs():
    prior=json.loads((BASE/"inputs.json").read_bytes())
    for p in (s.PLAN,s.CONTROL,Path(s.__file__),Path(s.registered.__file__),Path(s.a.__file__),
              Path(s.tilt.__file__),Path(s.slope.__file__),Path(s.between.__file__)):
        check(digest(p)==prior["files"][p.name],"changed solver")
    plan=digest(s.PLAN.with_name("slide16.md"))
    check(plan=="5185004ddefbd61aa98f2f1e7152fc1c4b384e5afdf4fe5f21eed4fe8b3f1ae4","protocol")
    return prior,dict(plan=plan,code=digest(__file__),inputs=digest(BASE/"inputs.json"),
                      audit=digest(old.__file__))


def acquire(tag):
    resource.setrlimit(resource.RLIMIT_AS,(2560*1024**2,)*2)
    check(len(os.sched_getaffinity(0))==1 and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU")
    prior,pins=inputs()
    r,i,c,h,m=CASES[tag]
    cfg=prior["meshes"][str(r)]["registration"]
    value=s.solve(r,s.CROPS[c],h/4,bool(i),m/16,cfg["k0"],cfg["dt"],None)
    old.inspect(value,i)
    with (OUT/(tag+".json")).open("x") as f:
        json.dump(dict(pins=pins,case=tag,value=value),f,sort_keys=True,allow_nan=False)


if __name__=="__main__":
    acquire(sys.argv[1])
