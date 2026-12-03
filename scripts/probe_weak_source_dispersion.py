"""Measure the weak native Meep source at fixed mask, transverse aperture and FDTD mesh."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import meep as mp
import numpy as np

from check_third_meep_source import POLS,digest,external,joint
from measure_continuous_step import representation
from measure_vector_step_meep import CLAD,FREQ

PROTOCOL=Path("docs/verification/vector-eme-third-meep-source-refinement-protocol.json")
BASE=Path("docs/verification")
SETTINGS=((24,6.),(24,7.5),(32,6.),(32,7.5))


def run(raw,references,mesh,span,width):
    base=BASE/f"vector-eme-third-meep-source-{width}.json"
    prior=json.loads(base.read_bytes())
    if prior["mirror_signs"]!=[1,1]:raise ValueError("The independently measured physical parity changed.")
    folder=raw/f"w{width}-r{mesh}-span{span}"
    folder.mkdir(exist_ok=True,parents=True)
    marker=folder/"receipt.json";field_file=folder/"fields.npz"
    binding=dict(protocol=digest(PROTOCOL),source=digest(Path(__file__)),baseline=digest(base),
                 core_material=digest(Path("scripts/measure_continuous_step.py")),
                 field_references=[digest(p/"arrays.npz") for p in references],meep=mp.__version__,
                 core_width_nm=width,resolution=mesh,eigensolver_resolution=2*mesh,span_um=span,aperture_um=span-1)
    if marker.exists():
        result=json.loads(marker.read_bytes())
        if result["binding"]!=binding or result["fields_sha256"]!=digest(field_file):raise ValueError("The native source acquisition changed.")
        return result
    if mesh==24 and span==6.:raise ValueError("The original field-verified source already occupies the baseline cell of this factorial.")
    coords=np.arange(-50,51)/20
    templates=[[joint(f) for f in external(p,width/1000,coords)] for p in references]
    sim=mp.Simulation(cell_size=mp.Vector3(6,span,span),resolution=mesh,Courant=.5,k_point=mp.Vector3(),
                symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],eps_averaging=True,default_material=mp.Medium(epsilon=CLAD),
                boundary_layers=[mp.PML(.625,direction=mp.X),mp.PML(.5,direction=mp.Y),mp.PML(.5,direction=mp.Z)],
                **representation("binary-function",(width/1000,width/1000)))
    plane=mp.Volume(center=mp.Vector3(-1.875),size=mp.Vector3(0,span-1,span-1))
    rows=[];values=[];start=perf_counter()
    try:
        sim.init_sim()
        for band in (1,2):
            eigen=sim.get_eigenmode(FREQ,mp.X,plane,band,mp.Vector3(),parity=mp.EVEN_Y+mp.EVEN_Z,resolution=2*mesh,eigensolver_tol=1e-12)
            fields=np.asarray([[[eigen.amplitude(mp.Vector3(-1.875,y,z),c) for z in coords] for y in coords] for c in POLS])
            values.append(fields)
            target=joint(fields);overlap=[[float(abs(np.vdot(f,target))) for f in basis] for basis in templates]
            rows.append(dict(band=band,real_n=float(eigen.k.x/FREQ),frequency=float(eigen.freq),velocity=float(eigen.group_velocity),overlap=overlap))
    finally:sim.reset_meep()
    for i,row in enumerate(rows):
        margin=min(v[2]-max(rows[1-i]["overlap"][j][2],*v[:2]) for j,v in enumerate(row["overlap"]))
        checks=dict(field=min(v[2] for v in row["overlap"])>=.95,identity_margin=margin>=.05,
                    positive_velocity=row["velocity"]>0,frequency=abs(row["frequency"]/FREQ-1)<=1e-5,
                    guided=row["real_n"]>float(np.sqrt(CLAD)))
        row.update(identity_margin=margin,gates=checks,admitted=all(checks.values()),light_line_surplus=row["real_n"]-float(np.sqrt(CLAD)))
    np.savez_compressed(field_file,y_um=coords,z_um=coords,Ey_Ez_Hy_Hz=values)
    result=dict(binding=binding,fields_sha256=digest(field_file),candidates=rows,seconds=perf_counter()-start)
    marker.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(width,mesh,span,[(r["band"],r["real_n"],r["admitted"]) for r in rows],flush=True)
    return result


def compare(raw):
    studies=[]
    for width in (460,500):
        original=BASE/f"vector-eme-third-meep-source-{width}.json"
        base=json.loads(original.read_bytes())
        for mesh,span in SETTINGS:
            if mesh==24 and span==6.:
                rows=base["candidates"]
                row=dict(baseline_sha256=digest(original),fields_sha256=base["fields_sha256"],seconds=base["actual_cpu_wall_s"],candidates=rows)
            else:
                marker=raw/f"w{width}-r{mesh}-span{span}"/"receipt.json"
                row=json.loads(marker.read_bytes());rows=row["candidates"]
                if row["binding"]["protocol"]!=digest(PROTOCOL) or row["fields_sha256"]!=digest(marker.with_name("fields.npz")):
                    raise ValueError("The refined source data or registered protocol changed.")
            binding=max(rows,key=lambda r:min(v[2] for v in r["overlap"]))
            studies.append(dict(width_nm=width,mesh=mesh,span_um=span,aperture_um=span-1,
                        n_eff=binding["real_n"],light_line_surplus=binding["real_n"]-float(np.sqrt(CLAD)),
                        band=binding["band"],physical_field_overlaps=[v[2] for v in binding["overlap"]],admitted=binding["admitted"],native=row))
    eligible=[]
    for mesh,span in SETTINGS:
        cell=[r for r in studies if r["mesh"]==mesh and r["span_um"]==span]
        adjacent=[r for r in studies if r["width_nm"]==460 and ((r["mesh"]==mesh)^(r["span_um"]==span))]
        if all(r["admitted"] for r in cell) and any(r["admitted"] for r in adjacent):eligible.append(dict(mesh=mesh,span_um=span))
    return dict(protocol_sha256=digest(PROTOCOL),cladding_index=float(np.sqrt(CLAD)),cases=studies,eligible_bilateral_settings=eligible)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op",choices=("acquire","compare"));parser.add_argument("raw",type=Path)
    parser.add_argument("--width",type=int,choices=(460,500));parser.add_argument("--mesh",type=int,choices=(24,32))
    parser.add_argument("--span",type=float,choices=(6.,7.5));parser.add_argument("--output",type=Path)
    args=parser.parse_args();mp.verbosity(0)
    if args.op=="acquire":
        run(args.raw,[Path("datasets/vector-mode-eme/open-step/r24-p0.5"),Path("datasets/weak-port-window/recovered/w6.0-p0.75")],args.mesh,args.span,args.width)
    else:args.output.write_text(json.dumps(compare(args.raw),separators=(",",":"),allow_nan=False)+"\n")
