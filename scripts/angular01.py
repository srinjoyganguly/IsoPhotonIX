"""Independent angular quadrature. Read the new material certificate but no loaded signals."""
import argparse
import json
from pathlib import Path
import resource

import numpy as np

from scripts import ring_oblique30 as axis, ring_tilt30 as tilt, ring_slope01 as slope
from scripts.ring_oblique30 import check, digest
from scripts.prepare_quarter01 import verify_ports

PLAN = axis.EV/"ring-angular01.md"
LABELS = ("axis","diag","shifted","tilt","tilt2","slope","slope2")


def registration(root,r):
    a = root/"ring-quarter01"/str(r)
    verify_ports(root,r)
    _,pins,dt,prior = axis.setup(root,r,.5)
    g = json.loads((a/"certificate.json").read_bytes())["cases"]["bottom-reference"]["0.25"]
    check(abs(g["native_dt_um_over_c"]-dt)<=1e-9,"clock")
    for f in (a/"certificate.json",a/"bottom-reference-port.npz",PLAN,Path(__file__),
              Path(tilt.__file__),Path(slope.__file__)):
        pins[f.name] = digest(f)
    return {"mesh":r,"pins":pins,"dt":dt,"k0":2*np.pi/prior["lambda_um"]}


def cases():
    for i,label in enumerate(LABELS):
        for j in (0,1):
            for h in ((1,0,2) if i in (3,4) else (1,)):
                yield f"{label}-{j}-{h}",i,j,h
        if i in (3,5):
            yield f"{label}-dual",i,0,1


def acquire(root,home,r,name):
    target = home/str(r)
    target.mkdir(exist_ok=True)
    cfg = registration(root,r)
    if name=="register":
        with (target/"registration.json").open("x") as stream:
            json.dump(cfg,stream,sort_keys=True,allow_nan=False)
        return
    check(cfg==json.loads((target/"registration.json").read_bytes()),"changed source")
    (_,i,j,h), = [c for c in cases() if c[0]==name]
    dt,k0,c,z = cfg["dt"],cfg["k0"],(1.45,1.65)[j],h/4
    tags = dict(case=name,registered=digest(target/"registration.json"))
    if i<3:
        with np.load(root/"ring-quarter01"/str(r)/"bottom-reference-port.npz") as data:
            answer = axis.solve(r,c,z,axis.BANDS[i],dt,k0,data["eps"])
    else:
        module = tilt if i<5 else slope
        b = None
        if name.endswith("-dual"):
            main = target/(LABELS[i]+"-0-1.json")
            row = json.loads(main.read_bytes())
            check(row["pins"]==dict(tags,case=main.stem),"changed primal")
            tags["primal"] = digest(main)
            b = row["value"]["index"]
        answer = module.solve(r,c,z,.5 if i in (4,6) else 0.,k0,dt,b)
    with (target/(name+".json")).open("x") as stream:
        json.dump(dict(pins=tags,value=answer),stream,sort_keys=True,allow_nan=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("r",type=int,choices=(24,28))
    p.add_argument("name",choices=["register"]+[n for n,*_ in cases()])
    a = p.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(2560*1024**2,)*2)
    acquire(a.data,a.output,a.r,a.name)
