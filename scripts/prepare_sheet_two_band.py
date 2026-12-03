"""Generate the registered wide guide and native signed CPU cases through the public study model."""
import argparse
import json
from pathlib import Path

from backend.study3d import Waveguide3DConfig

ROOT=Path(__file__).resolve().parents[1]


def config(mesh,band,direction,amplitude=1.,observed=True):
    study=json.loads((ROOT/"examples/finite-waveguide-3d.json").read_bytes())
    g=study["geometry"];g["name"]="Wide finite-height two-band waveguide"
    g["domain"]={"x":6.,"y":4.5,"z":4.}
    core=next(obj for obj in g["objects"] if obj["id"]=="core")
    core.update(size={"x":6.,"y":1.5,"z":.5},refractive_index=2.5)
    g["objects"]=[core]
    study.update(geometry=g,wavelength_um=1.55,cladding_index=1.44,resolution=mesh,duration_fs=110.,
        pml_um=.75,solver="fdtdx",device="cpu",sheet_source=dict(x_um=0.,component="Ey",amplitude=amplitude,direction=direction,mode_band=band))
    if observed:study.update(sheet_modal_x_um=[-1.5,-.5,.5,1.5],sheet_mode_count=2)
    return Waveguide3DConfig.model_validate(study).model_dump(by_alias=True)


def cases():
    for mesh in (18,20):
        for band in (1,2):
            for direction in ("+","-"):
                yield f"r{mesh}-b{band}-"+("positive" if direction=="+" else "negative"), config(mesh,band,direction)
    yield "r18-b2-minus-half",config(18,2,"+",-.5)
    yield "r18-b1-unobserved",config(18,1,"+",observed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);a=p.parse_args()
    for name,cfg in cases():
        dest=a.data/name/"config.json";payload=json.dumps(cfg,indent=2)+"\n"
        if dest.exists() and dest.read_text()!=payload:raise ValueError("Existing case has different native configuration.")
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(payload)
