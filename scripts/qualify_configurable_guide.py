"""Generate the registered finite-height product controls and run individual native measurements."""
import argparse
import json
from pathlib import Path


def inputs(directory,mesh=14):
    from backend.study3d import Waveguide3DConfig,example3d
    baseline=example3d().model_dump(by_alias=True)
    g=baseline["geometry"];g["objects"]=[o for o in g["objects"] if o["id"]=="core"]
    g["domain"]=dict(x=8.,y=4.,z=4.)
    core=g["objects"][0];core["size"]=dict(x=8.,y=1.2,z=.5);core["refractive_index"]=2.1
    baseline.update(resolution=mesh,pml_um=.75,duration_fs=150.,wavelength_um=1.55,cladding_index=1.44,solver="meep",device="cpu")
    for role in ("band1", "band1-short","band1-reverse","band2","band2-short","band2-reverse","dipoles-plus","dipoles-minus","periodic-y"):
        dipoles=role.startswith("dipoles");sign=-1 if role.endswith("reverse") else 1
        if dipoles:
            a=-1. if role.endswith("minus") else 1.
            sources=[dict(kind="electric-dipole",x_um=-2.,y_um=.1,z_um=.1,component="Ey",amplitude=a),
                     dict(kind="electric-dipole",x_um=-2.,y_um=-.1,z_um=.1,component="Ez",amplitude=.5*a)]
        else:
            sources=[dict(kind="guided-mode",x_um=-2.*sign,band=2 if role.startswith("band2") else 1,direction=sign)]
        controls=dict(sources=sources,monitor_x_um=[-.5,.5],bands=[1,2],y_boundary="periodic" if role=="periodic-y" else "pml")
        cfg=Waveguide3DConfig.model_validate(dict(baseline,experiment=controls,duration_fs=120. if role.endswith("short") else 150.))
        file=directory/(role+".json");payload=cfg.model_dump_json(by_alias=True,indent=2)+"\n"
        if file.exists() and file.read_text()!=payload:raise ValueError("Refusing to change existing physical acquisition settings.")
        file.write_text(payload)


def acquire(directory,role):
    from backend.adapters.meep3d_adapter import run
    from scripts.loaded_ring_x_registration import digest
    config=directory/(role+".json");out=directory/role;out.mkdir(exist_ok=True)
    report=out/"result.json";arrays=out/"arrays.npz"
    if report.exists():
        old=json.loads(report.read_bytes())
        if old["control_input_sha256"]!=digest(config) or old["arrays_sha256"]!=digest(arrays):
            raise ValueError("Prior physical acquisition differs from its receipt.")
        return
    result=run(json.loads(config.read_bytes()),out)
    result.update(control_input_sha256=digest(config),arrays_sha256=digest(arrays))
    report.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path);p.add_argument("role")
    a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True)
    if a.role in ("inputs","inputs-r16"):inputs(a.directory,16 if a.role=="inputs-r16" else 14)
    else:acquire(a.directory,a.role)
