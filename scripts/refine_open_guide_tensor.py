"""Refine both open-guide Maxwell matrices under the frozen tensor acquisition protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


PROTOCOL=Path("docs/verification/vector-lossy-shared-tensor-refinement-protocol.json")
BASE=Path("docs/verification/vector-lossy-shared-tensor.json")
K0=2*np.pi/1.55


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_stage(root,res):
    from measure_open_vector_modes import CLAD,CORE,acquire
    folder=root/"native"
    folder.mkdir(parents=True,exist_ok=True)
    n=3*res
    config=dict(wavelength_um=1.55,background_index=[CLAD,0.],pml_um=.4,
                guess_index=1.8,mode_count=1,single_mode_refinement=True,span_um=[3.,3.],grid=[n,n])
    for k in (0.,.001):
        acquire(folder,f"r{res}-w3.0-p0.4-k{k}",dict(size_um=[.5,.22],index=[CORE,k]),config)


def tidy_stage(root,res):
    from check_open_guide_tensor import audit_and_solve
    for k in (0.,.001):
        audit_and_solve(root/"tidy",root/"native",res,k)


def summarize(root,coarse_native):
    from check_open_lossy_tidy import native,overlap
    prior=json.loads(BASE.read_bytes())
    base=next(row for row in prior["cases"] if row["resolution"]==40)
    rows=[dict(resolution=40,real_index=base["real_index"],
        native_real_index=base["measurements"][0]["native_n"][0],incremental_power_attenuation_per_um=base["incremental_power_attenuation_per_um"],
        native_incremental_power_attenuation_per_um=base["native_incremental_power_attenuation_per_um"])]
    for res in (56,80):
        records=[];local=[];source=[];cross=[]
        for k in (0.,.001):
            fp=root/"tidy"/f"r{res}-k{k}"/"receipt.json"
            measured=json.loads(fp.read_bytes())
            if digest(fp.with_name("fields.npz"))!=measured["fields_sha256"]:
                raise ValueError("Retained vendor E/H modes changed.")
            n,fields,identity=native(root/"native",res,k)
            if measured["native_sha256"]!=identity:
                raise ValueError("Independent solver used a different native field for identity.")
            _,reference,_=native(coarse_native,40,k)
            native_overlap=overlap(reference,fields)
            selected=measured["selected_candidate"]
            q=complex(*measured["n_eff"][selected])
            native_receipt=json.loads((root/"native"/f"r{res}-w3.0-p0.4-k{k}"/"receipt.json").read_bytes())
            cross.append(measured["identity_pass"] and native_overlap>=.95)
            records.append(dict(vendor=measured,native=native_receipt,native_to_r40_overlap=native_overlap))
            local.append(q);source.append(n)
        alpha=2*K0*(local[1].imag-local[0].imag)
        native_alpha=2*K0*(source[1].imag-source[0].imag)
        error_n=max(abs(a.real/b.real-1) for a,b in zip(source,local))
        error_loss=abs(native_alpha/alpha-1)
        rows.append(dict(resolution=res,real_index=local[0].real,native_real_index=source[0].real,
            incremental_power_attenuation_per_um=alpha,native_incremental_power_attenuation_per_um=native_alpha,
            relative_real_index_error=error_n,relative_attenuation_error=error_loss,
            measurements=records,gates=dict(identity=all(cross),index=all(cross) and error_n<=.005,loss=all(cross) and error_loss<=.05)))
    changes=[]
    for lo,hi in zip(rows,rows[1:]):
        values={}
        for solver,prefix in (("tidy3d",""),("native","native_")):
            delta_n=abs(lo[prefix+"real_index"]/hi[prefix+"real_index"]-1)
            delta_a=abs(lo[prefix+"incremental_power_attenuation_per_um"]/hi[prefix+"incremental_power_attenuation_per_um"]-1)
            values[solver]=dict(relative_real_index_change=delta_n,relative_incremental_loss_change=delta_a,
                                passed=delta_n<=.005 and delta_a<=.03)
        changes.append(dict(from_mesh=lo["resolution"],to_mesh=hi["resolution"],**values))
    return dict(protocol_sha256=digest(PROTOCOL),coarse_source_sha256=digest(BASE),cases=rows,changes=changes,
        all_fine_identity_and_agreement=all(all(row["gates"].values()) for row in rows[1:]),
        both_fine_intervals_converged=all(row[s]["passed"] for row in changes for s in ("tidy3d","native")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("native","tidy","report"));parser.add_argument("root",type=Path)
    parser.add_argument("--mesh",type=int,choices=(56,80));parser.add_argument("--original-native",type=Path);parser.add_argument("--output",type=Path)
    args=parser.parse_args();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    if args.stage=="native":
        native_stage(args.root,args.mesh)
    elif args.stage=="tidy":
        tidy_stage(args.root,args.mesh)
    else:
        args.output.write_text(json.dumps(summarize(args.root,args.original_native),separators=(",",":"),allow_nan=False)+"\n")
