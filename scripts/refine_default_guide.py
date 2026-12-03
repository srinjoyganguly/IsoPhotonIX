"""Qualify locally acquired binary-geometry Tidy3D fields against a matched aperture and native physical mode."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
from check_open_lossy_tidy import K0, native, overlap, run_stage, sha


PROTOCOL=Path("docs/verification/vector-lossy-default-refinement-protocol.json")


def compare(raw, original, fine):
    cases=[]
    for res in (40,56,80):
        rows=[]
        for k in (0.,.001):
            external=run_stage(raw,res,3.,k)
            field_path=raw/f"r{res}-w3.0-k{k}"/"fields.npz"
            internal,fields,native_hash=native(original if res==40 else fine,res,k)
            with np.load(field_path,allow_pickle=False) as measured:
                score=overlap(measured["tangential_EH"],fields)
            rows.append(dict(k=k,external_n=external["n_eff"],native_n=[internal.real,internal.imag],
                             normalized_EH_overlap=score,external_archive_sha256=sha(field_path),
                             native_archive_sha256=native_hash,wall_s=external["cpu_wall_s"] if "cpu_wall_s" in external else external.get("wall_s")))
        a,b=rows
        n_ext=a["external_n"][0];n_native=a["native_n"][0]
        alpha=2*K0*(b["external_n"][1]-a["external_n"][1])
        native_alpha=2*K0*(b["native_n"][1]-a["native_n"][1])
        dn=abs(n_native/n_ext-1);da=abs(native_alpha/alpha-1)
        cases.append(dict(resolution=res,observations=rows,external_real_index=n_ext,external_alpha_per_um=alpha,
            native_real_index=n_native,native_alpha_per_um=native_alpha,relative_index_difference=dn,relative_attenuation_difference=da,
            gates=dict(identity=min(r["normalized_EH_overlap"] for r in rows)>=.95,real_index=dn<=.005,attenuation=da<=.05)))
    changes=[]
    for a,b in zip(cases,cases[1:]):
        n=abs(a["external_real_index"]/b["external_real_index"]-1)
        loss=abs(a["external_alpha_per_um"]/b["external_alpha_per_um"]-1)
        changes.append(dict(resolutions=[a["resolution"],b["resolution"]],relative_index=n,relative_loss=loss,
                            index_pass=n<=.005,loss_pass=loss<=.03))
    return dict(protocol_sha256=sha(PROTOCOL),coarse_source_sha256=sha(Path("docs/verification/vector-lossy-tidy.json")),
                native_fine_sha256=sha(Path("docs/verification/vector-lossy-shared-tensor-refinement.json")),cases=cases,changes=changes,
                qualification="One returned candidate at each material state. Field overlap identifies its polarization but does not bound overlap against unreturned eigenmodes.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","original","fine","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    with (args.raw/".refinement.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        args.output.write_text(json.dumps(compare(args.raw,args.original,args.fine),separators=(",",":"),allow_nan=False)+"\n")
