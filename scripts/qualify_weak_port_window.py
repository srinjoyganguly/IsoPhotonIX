"""Acquire the registered signed projects and track three physical vector modes across window and absorber changes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from backend.project import normalize_project
from backend.vector_eme_project import vector_example


PROTOCOL=Path("docs/verification/vector-eme-near-cutoff-window-protocol.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def acquire(raw):
    for span,pml in ((6.,.75),(7.5,.5),(7.5,.75)):
        stem=f"w{span}-p{pml}";folder=raw/stem
        cfg=vector_example("step",resolution=20,modes=3).model_dump()
        cfg["geometry"]["domain"].update(y=span,z=span)
        cfg["pml_um"]=pml
        project=normalize_project(cfg);path=raw/(stem+".json")
        if path.exists():
            previous=normalize_project(json.loads(path.read_bytes()))
            if previous.compile().model_dump()!=project.compile().model_dump():
                raise ValueError("Registered transverse study changed.")
        else:path.write_text(project.model_dump_json(indent=2))
        if not (folder/"metadata.json").is_file():
            with (raw/(stem+".log")).open("w") as out:
                subprocess.run([sys.executable,"-m","isophotonix","run",str(path),"--output",str(folder)],
                               stdout=out,stderr=subprocess.STDOUT,check=True)
        print(stem,digest(folder/"arrays.npz"),flush=True)


def common(field,side):
    n=field.shape[-1]
    start=(n-side)//2
    if n<side or (n-side)%2:
        raise ValueError("The physical Yee sites do not coincide in the two domains.")
    return field[...,start:start+side,start:start+side]


def normalized(field):
    return field/np.linalg.norm(field)


def compare(raw,original):
    projects=[(6.,.5,original)]+[(span,p,raw/f"w{span}-p{p}") for span,p in ((6.,.75),(7.5,.5),(7.5,.75))]
    with np.load(original/"arrays.npz",allow_pickle=False) as native:
        e0,h0=native["E"],native["H"];base_s=native["S"][0]
    rows=[]
    for width,pml,folder in projects:
        meta=json.loads((folder/"metadata.json").read_bytes());w=meta["wavelengths"][0]
        grid=round(width*20)
        if meta["grid_shape"]!=[grid,grid] or meta["reference_planes_x_um"]!=[-20.,20.]:
            raise ValueError("The registered native grid or reference planes changed.")
        cfg=meta["config"]
        if cfg["pml_um"]!=pml or cfg["mode_count"]!=3 or cfg["wavelength_um"]!=[1.55]:
            raise ValueError("Different external ports or material were supplied.")
        with np.load(folder/"arrays.npz",allow_pickle=False) as f:
            e,h=f["E"],f["H"];s=f["S"][0];beta=f["beta"][0]
        terminals=[]
        for side in range(2):
            by_mode=[]
            for mode in range(3):
                a=common(e[side,mode,1:],120);b=common(h[side,mode,1:],120)
                scores=[abs((np.vdot(normalized(e0[side,index,1:]),normalized(a))+
                             np.vdot(normalized(h0[side,index,1:]),normalized(b)))/2) for index in range(3)]
                order=np.argsort(scores)[::-1];identified=int(order[0])
                source=side*3+mode
                reflection=s[source,source];through=s[(1-side)*3+mode,source]
                n=beta[side,mode]*1.55/(2*np.pi)
                kappa=np.sqrt(beta[side,mode]**2-(2*np.pi/1.55*cfg["background_index"])**2)
                stats=w["modes"][side][mode]
                residual=w["native_continuity_residuals"][0][source]
                margin=float(scores[order[0]]-scores[order[1]])
                by_mode.append(dict(mode=mode+1,matched_original=identified+1,overlaps=np.asarray(scores).tolist(),margin=margin,
                    field_identified=bool(scores[identified]>=.95 and margin>=.05),label_preserved=identified==mode,
                    identity_pass=bool(identified==mode and scores[identified]>=.95 and margin>=.05),
                    n_eff=[n.real,n.imag],cladding_amplitude_scale_um=float(1/kappa.real) if kappa.real>0 else None,
                    native_eigen_residual=stats["residual"],pml_intensity_fraction=stats["pml_intensity_fraction"],
                    interface_residual=residual,continuity_pass=residual<=.10,
                    through=[through.real,through.imag],reflection=[reflection.real,reflection.imag],
                    through_change_same_ordinal=float(abs(through-base_s[(1-side)*3+mode,source])),
                    reflection_change_same_ordinal=float(abs(reflection-base_s[source,source]))))
            terminals.append(by_mode)
        rows.append(dict(width_um=width,pml_um=pml,arrays_sha256=digest(folder/"arrays.npz"),
            metadata_sha256=digest(folder/"metadata.json"),cpu_wall_s=meta["timings"]["total_s"],terminals=terminals))
    return dict(protocol_sha256=digest(PROTOCOL),wavelength_um=1.55,measured=rows,
                scope="Finite three-mode basis, two physical terminal planes. Independent 3D time-domain calibration resolves only the first two modes.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path);p.add_argument("original",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args();args.raw.mkdir(parents=True,exist_ok=True)
    acquire(args.raw)
    args.output.write_text(json.dumps(compare(args.raw,args.original),separators=(",",":"),allow_nan=False)+"\n")
