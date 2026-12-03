"""Measure the reciprocal retarded electric Green function across the finite guide wall."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.loaded_ring_x_registration import ROOT,digest

A=dict(x_um=-.76,y_um=.22,z_um=.11)
B=dict(x_um=.74,y_um=-.16,z_um=.29)
CASES={"a-ey":(A,"Ey",B),"b-ey":(B,"Ey",A),"b-ez":(B,"Ez",A)}


def expected(name):
    config=json.loads((ROOT/"examples"/"finite-guide-multimode.json").read_bytes())
    config.update(resolution=14,duration_fs=150.)
    driver,axis,receiver=CASES[name]
    config["experiment"]["sources"]=[dict(kind="electric-dipole",component=axis,amplitude=1.,**driver)]
    config["experiment"]["field_probes_um"]=[receiver]
    return config


def identity():
    return {s:digest(ROOT/"backend"/"adapters"/s) for s in ("meep3d_adapter.py","meep_guide_ports.py")}


def acquire(path,name):
    from backend.adapters.meep3d_adapter import run
    directory=path/name;directory.mkdir(exist_ok=True)
    cfg=expected(name);before=identity();m=run(cfg,directory)
    if before!=identity():raise RuntimeError("Native adapter changed during acquisition.")
    public=dict(native_hashes=before,config=cfg,field_sha256=digest(directory/"arrays.npz"),
                versions=m["versions"],compute_s=m["timings"]["compute_s"],target=m["actual_device"],
                time_steps=m["time_steps"],samples=m["point_probe_samples"],time_step_fs=m["time_step_fs"])
    (directory/"receipt.json").write_text(json.dumps(public,indent=2)+"\n")


def review(path):
    values={};records={}
    for name in CASES:
        directory=path/name;a=directory/"arrays.npz";r=json.loads((directory/"receipt.json").read_bytes())
        if r["config"]!=expected(name) or r["field_sha256"]!=digest(a) or r["target"]!="CPU":
            raise ValueError("Unrelated or corrupted point fields.")
        with np.load(a,allow_pickle=False) as d:
            values[name]=(d["probe_signed_native_fields"][:,0,:3],d["probe_native_dft"][0,:3],d["probe_e_time_fs"])
        records[name]={k:v for k,v in r.items() if k!="config"}
    diag=abs(values["a-ey"][1][1])
    checks={}
    for name,other,c in (("yy","b-ey",1),("zy_yz","b-ez",2)):
        u,v=values["a-ey"],values[other]
        if not np.array_equal(u[2],v[2]):raise ValueError("Native clocks differ.")
        a,b=u[0][:,c],v[0][:,1]
        f,g=u[1][c],v[1][1]
        rel=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.finfo(float).tiny))
        complex_error=float(abs(f-g)/max(abs(f),np.finfo(float).tiny))
        phase=float(abs(np.angle(f*g.conjugate())))
        fraction=float(abs(f)/diag)
        checks[name]=dict(forward=[f.real,f.imag],reverse=[g.real,g.imag],magnitude_to_yy=fraction,relative_time_l2=rel,
            relative_complex_error=complex_error,absolute_phase_error_rad=phase,
            qualified=bool(fraction>=.001 and max(rel,complex_error)<=.005 and phase<=.01))
    return dict(protocol_sha256=digest(ROOT/"docs"/"verification"/"guide-point-reciprocity-protocol.json"),
        source_sha256=digest(Path(__file__)),a_um=A,b_um=B,measurements=records,green_function=checks,
        qualified=all(v["qualified"] for v in checks.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("data",type=Path);parser.add_argument("output",type=Path)
    parser.add_argument("--worker",choices=CASES)
    args=parser.parse_args();data=args.data.resolve();data.mkdir(parents=True,exist_ok=True)
    if args.worker:
        acquire(data,args.worker)
    else:
        for name in CASES:
            if (data/name/"receipt.json").is_file():continue
            with (data/(name+".log")).open("w") as log:
                subprocess.run([sys.executable,"-m","scripts.qualify_guide_reciprocity",str(data),str(args.output),"--worker",name],check=True,stdout=log,stderr=subprocess.STDOUT)
        args.output.write_text(json.dumps(review(data),indent=2,allow_nan=False)+"\n")
