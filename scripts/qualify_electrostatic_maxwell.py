"""Compare real local electrode charge to the registered printed Maxwell 2D matrix entry."""
import argparse
import json
from pathlib import Path

import numpy as np

from backend.electrostatic_solver import EPSILON_0_F_PER_M, solve_electrostatic
from scripts.qualify_electrostatic import ROOT, digest, retain

PROTO = ROOT/"docs/verification/electrostatic-maxwell-protocol.json"
COMPANION = {
    "url":"https://oss.jishulink.com/caenet/forums/upload/2014/09/20/389/4798001606670.pdf#page=26",
    "sha256":"f7384214644ff392c30f97a5f3587c6502fea471f308cbedbb760b80f22f0bb8",
    "bytes":833887,
    "scope":"Ansys-authored release 14.5, 21 May 2013, Example 3 pp. 20–26. The geometry on p. 22, voltage assignments on p. 23 and second-pass 221.49 pF matrix on p. 26 independently corroborate the 2020 R2 workshop. The older adaptation criterion is 1%, the newer one 0.5%.",
}


def run(folder, output, original):
    protocol=json.loads(PROTO.read_bytes())
    filed=protocol["reference_last_adaptive_C_pF_per_m"]
    tol=protocol["gates"];outcomes={};gates={}
    local_source=None
    if original:
        if original.stat().st_size!=COMPANION["bytes"] or digest(original)!=COMPANION["sha256"]:
            raise ValueError("Unexpected revision of the older, independently viewed Maxwell workshop.")
        local_source=str(original.resolve().relative_to(ROOT)) if original.resolve().is_relative_to(ROOT) else str(original.resolve())
    folder.mkdir(exist_ok=True,parents=True)
    for ny,nz in protocol["grids_ny_nz"]:
        for material,eps in (("air",protocol["config"]["background_epsilon_r"]),("vacuum",1.)):
            cfg={**protocol["config"],"ny":ny,"nz":nz,"background_epsilon_r":eps}
            result,arrays=solve_electrostatic(cfg)
            name=f"{material}-{ny}x{nz}"
            computed=result["capacitance_F_per_m"]*1e12
            analytic=EPSILON_0_F_PER_M*eps*(cfg["width_um"]/cfg["height_um"])*1e12
            diff=computed-filed
            ez=tol["uniform_Ez_analytic_V_per_m"]
            field=max(np.max(abs(arrays["Ey_V_per_m"])),np.max(abs(arrays["Ez_V_per_m"]-ez)))/abs(ez)
            conserved=max(result[k] for k in ("charge_imbalance_relative","capacitance_difference_relative","gauss_residual_relative"))
            within=abs(diff)<=tol["registered_air_difference_within_half_printed_increment_pF_per_m"]
            outcomes[name]={
                "config":cfg,"summary":result,"native":retain(folder,name,arrays),
                "local_numeric_pF_per_m":computed,"analytical_pF_per_m":analytic,"vendor_matrix_pF_per_m":filed,
                "local_minus_file_pF_per_m":diff,"relative_signed_difference":diff/filed,
                "within_vendor_print_rounding":bool(within),"electric_field_normalized_linf":float(field),
                "ideal_25mm_extrusion_from_local_pF":.025*computed,
            }
            gates[name+"_analytic_and_conservation"]=bool(abs(computed/analytic-1)<=tol["uniform_C_vs_independent_analytic_relative_max"]
                    and field<=tol["uniform_electric_field_relative_error_max"] and conserved<=tol["terminal_energy_and_Gauss_relative_max"])
            if material=="air":
                gates[name+"_registered_printed_matrix"]=bool(within)
    for material in ("vacuum","air"):
        caps=[v["local_numeric_pF_per_m"] for k,v in outcomes.items() if k.startswith(material)]
        gates[material+"_mesh"]=bool(abs(caps[0]/caps[1]-1.)<=tol["mesh_difference_relative_max"])
    report={
        "schema":"isophotonix-electrostatic-maxwell-benchmark","protocol_sha256":digest(PROTO),
        "solver_sha256":digest(ROOT/"backend/electrostatic_solver.py"),"qualification_sha256":digest(__file__),
        "vendor_source":protocol["source"],"independently_inspected_2013_edition":{**COMPANION,"verified_local_file":local_source},
        "geometry_and_depth_mapping":protocol["mapping"],"commercial_reference":"Published 2D Matrix1 pass 2, 221.49 pF for a one-metre extrusion. Relative to rounded displayed precision only.",
        "gates":gates,"qualification_pass":all(gates.values()),"measurements":outcomes,
        "source_precision":"The worked example labels 5.53 pF as an approximate 25 mm plate value. Direct multiplication of its displayed 221.49 pF by 0.025 yields 5.53725 pF (5.54 to nearest 0.01 pF). Only its primary 1 m matrix entry was used for the registered comparison.",
        "excluded_external_examples":protocol["rejected"],
    }
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print({k:round(v["local_numeric_pF_per_m"],9) for k,v in outcomes.items()})
    if not all(gates.values()):
        raise SystemExit("One or more preregistered commercial checks failed.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--corroborating-pdf",type=Path)
    args=parser.parse_args();run(args.data.resolve(),args.output,args.corroborating_pdf)
