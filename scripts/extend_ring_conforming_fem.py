"""Keep the original failed first-order FEM crosscheck and run the two prescribed refinements."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from scripts.check_ring_conforming_fem import solve
from scripts.loaded_ring_x_registration import ROOT,digest


def run(data,final=False):
    folder=ROOT/"docs/verification";source=folder/"ring-conforming-fem.json";old=json.loads(source.read_bytes())
    values={}
    for count in ((40,48) if final else (24,32)):
        dest=data/f"order1-height{count}-span3-flip0.json"
        if not dest.is_file():
            subprocess.run([sys.executable,"-m","scripts.extend_ring_conforming_fem",str(data),"--case",str(count)],check=True)
        values[str(count)]=json.loads(dest.read_bytes())
    central=old["cases"]["order2-height14-span3-flip0"]["tracked_neff"]
    previous=folder/"ring-fem-order-crosscheck.json"
    seed=(json.loads(previous.read_bytes())["n14_n24_n32_order1_errors"][-1] if final else old["order1_vs_order2_finest_difference"])
    errors=[seed,*[abs(v["tracked_neff"]-central) for v in values.values()]]
    ok=bool(all(v["tracked"] for v in values.values()) and errors[0]>errors[1]>errors[2] and max(errors if final else errors[1:])<=.002 and
        old["high_order_spread"]<=.0005 and old["wide_box_flipped_diagonal_difference"]<=.0002 and
        max(c["absolute_error"] for c in old["analytic_controls"].values())<=.0001)
    rankings={}
    for mesh,report in old["coarse_comparison"].items():
        rankings[mesh]={}
        for label,v in report.items():
            lo,hi=v["half_cell_error_reduction_range"]
            ranking="unresolved"
            if ok and lo>=.001:ranking="half-cell closer"
            if ok and hi<=-.001:ranking="zero closer"
            rankings[mesh][label]=dict(half_cell_error_reduction_range=[lo,hi],ranking=ranking)
    protocol="ring-fem-final-pair-protocol.json" if final else "ring-fem-order-crosscheck-protocol.json"
    result=dict(protocol_sha256=digest(folder/protocol),original_receipt_sha256=digest(source),
        source_sha256=digest(Path(__file__)),solver_sha256=digest(ROOT/"scripts/check_ring_conforming_fem.py"),new_cases=values,
        n14_n24_n32_order1_errors=errors,crosscheck_pass=ok,high_order_finite_range=old["high_order_finite_range"],
        coarse_comparison=rankings,scope="Local straight phase index only, with the original unchanged physical mesh thresholds.")


    if final:
        result["prior_failed_extension_sha256"]=digest(previous)
        result["n32_n40_n48_order1_errors"]=result.pop("n14_n24_n32_order1_errors")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("--case",type=int,choices=(24,32,40,48))
    p.add_argument("--output",type=Path);p.add_argument("--final",action="store_true");a=p.parse_args()
    if a.case:
        dest=a.data/f"order1-height{a.case}-span3-flip0.json";result=solve(1,a.case,3,False)
    else:
        if a.output is None:p.error("--output required")
        dest=a.output;result=run(a.data,a.final)
    with dest.open("x") as f:json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print(dest.name,flush=True)
