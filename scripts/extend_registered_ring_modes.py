"""Apply the unchanged physical local-mode gates to the independent 112/128 refinement bracket."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from scripts.loaded_ring_x_registration import ROOT,digest
from scripts.refine_registered_ring_modes import stem


def run(original,public,data):
    folder=ROOT/"docs/verification"
    primary=folder/"ring-local-refinement.json"
    old=json.loads(primary.read_bytes())
    if not any(not v["qualified_finite_bracket"] for v in old["local_refinement"].values()):
        raise ValueError("No unresolved prior local convergence bracket.")
    cases={}
    for m in (112,128):
        for shift in (0,.5):
            key=stem(m,1.45,shift);dest=data/(key+".json")
            if not dest.exists():
                with (data/(key+".log")).open("w") as stream:
                    subprocess.run([sys.executable,"-m","scripts.refine_registered_ring_modes",str(original),str(public),
                        str(data),str(data/"unused-combined.json"),"--case",str(m),"1.45",str(shift)],stdout=stream,stderr=subprocess.STDOUT,check=True)
            cases[key]=json.loads(dest.read_bytes())
            print(key,"complete",flush=True)
    checks={}
    for k,a in old["local_refinement"].items():
        vals=[entry["values"][k] for entry in cases.values()]
        delta=[abs(a["r24_zero"]-v)-abs(a["r24_half"]-v) for v in vals]
        eligible=bool(max(vals)-min(vals)<=.002 and a["r64_crop_sensitivity"]<=.0008 and
            all(r["tracked"] for r in [*cases.values(),*old["cases"].values()]))
        decision="unresolved"
        if eligible:
            if min(delta)>=.001:decision="half-cell closer"
            elif max(delta)<=-.001:decision="zero closer"
        checks[k]=dict(r80_r96=a["r80_r96_range"],r80_r96_eligible=a["qualified_finite_bracket"],
            r112_r128=[min(vals),max(vals)],r112_r128_span=max(vals)-min(vals),r112_r128_eligible=eligible,
            error_reduction_interval=[min(delta),max(delta)],r24_comparison=decision)
    return dict(protocol_sha256=digest(folder/"ring-local-refinement-extension-protocol.json"),original_receipt_sha256=digest(primary),
        source_sha256=digest(Path(__file__)),solver_sha256=digest(ROOT/"scripts/refine_registered_ring_modes.py"),
        cases=cases,brackets=checks,scope="Qualified means stable to the two tested local refinements and z placements at the fixed-material guide, not full 3D loaded-ring or commercial equivalence.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("original",type=Path);p.add_argument("public",type=Path)
    p.add_argument("data",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(run(a.original,a.public,a.data),separators=(",",":"),allow_nan=False)+"\n")
