"""Resolve coherent upper-half contributions for actual, phase-correlated tangent illuminations."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


SIDES = ("east","west")
MODELS = {"dual":("dual-left","dual-right","dual-notch-left"),
          "bare":("bare-left","bare-right","bare-notch-left")}
METHODS = {"power_form":"flux_coefficients","positive_joint":"positive_coefficients"}
PROTOCOL = Path("docs/verification/ring-loaded-return-paths-protocol.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def complex_array(encoded):
    v=np.asarray(encoded,float)
    return v[...,0]+1j*v[...,1]


def phasor(v):
    return [float(v.real),float(v.imag)]


def observation(u,a,b,side,baseline=None):
    norm=float(np.linalg.norm(a))
    if not np.isfinite(norm) or norm<=1e-20:
        return {"usable":False}
    i=side
    same=u[i,i]*a[i]/norm
    cross=u[i,1-i]*a[1-i]/norm
    measured=b[i]/norm
    combined=same+cross
    interference=float(2*(same.conjugate()*cross).real)
    if not np.isclose(abs(combined)**2,abs(same)**2+abs(cross)**2+interference,rtol=1e-12,atol=1e-14):
        raise ArithmeticError("Coherent path powers failed to reconstruct the complex sum.")
    out={"usable":True,"same_cut":phasor(same),"opposite_cut":phasor(cross),"measured":phasor(measured),
         "power_same":abs(same)**2,"power_opposite":abs(cross)**2,"interference":interference,
         "measured_power":abs(measured)**2,"prediction_error":abs(combined-measured),
         "weaker_than_same_site_incoming":bool(abs(b[i])<abs(a[i]))}
    if baseline is not None:
        bare=(baseline@a)[i]/norm
        delta=((u-baseline)@a)[i]/norm
        mix=2*(bare.conjugate()*delta).real
        if abs(bare+delta-combined)>1e-12:
            raise ArithmeticError("Fixed-input counterfactual failed complex closure.")
        out["fixed_input"]={"bare":phasor(bare),"change":phasor(delta),"power_bare":abs(bare)**2,
            "power_change":abs(delta)**2,"interference":float(mix),"l1_to_l2":float(np.sum(abs(a))/norm)}
    return out


def summarize(records,primary,holdout_pass,floor,both,common_floor):
    if len(records)!=12 or not all(v["usable"] for v in records.values()):
        return {"eligible":False,"classification":"unresolved tangent excitation"}
    core=records["(0, 2)/power_form"];rows=list(records.values())
    worst=max(r["prediction_error"] for r in rows)
    signal=min(abs(complex(*r["measured"])) for r in rows)
    eligible=bool(primary and holdout_pass and worst<=.05 and signal>3*floor)
    local=np.sqrt([r["power_same"] for r in rows])
    across=np.sqrt([r["power_opposite"] for r in rows])
    label="unresolved"
    if eligible and min(across)>3*max(local)+3*floor:label="opposite-cut propagation"
    if eligible and min(local)>3*max(across)+3*floor:label="same-cut upper return"
    result={"eligible":eligible,"classification":label,"actual_output_resolved":bool(signal>3*floor),
            "weaker_direction_in_all_windows":all(r["weaker_than_same_site_incoming"] for r in rows),
            "worst_observed_error":worst,"primary":core}
    if "fixed_input" in core:
        margin=min(abs(complex(*r["fixed_input"]["change"]))-3*common_floor*r["fixed_input"]["l1_to_l2"] for r in rows)
        result["fixed_input_change_resolved"]=bool(both and holdout_pass and worst<=.05 and margin>0)
        result["minimum_change_minus_threshold"]=margin
    return result


def measurements(point,name,drive,side):
    rows={}
    for key,p in point.items():
        for method,field in METHODS.items():
            matrix=p[name][method];slot=key+"/"+method
            if not matrix["usable"]:
                rows[slot]={"usable":False}
                continue
            waves=np.stack([complex_array(p["samples"][drive][s][field]) for s in SIDES])
            bare=p["bare"][method]
            base=complex_array(bare["U"]) if name=="dual" and bare["usable"] else None
            rows[slot]=observation(complex_array(matrix["U"]),waves[:,0],waves[:,1],side,base)
    return rows


PATH_COLUMNS=("drive","side","eligible","classification","weaker_direction_all_windows","output_resolved",
    "worst_prediction_error","same_cut_complex","opposite_cut_complex","measured_outgoing_complex",
    "coherent_interference_power","fixed_input_change_resolved","fixed_input_bare_complex",
    "fixed_input_change_complex","fixed_input_interference_power","fixed_input_minimum_margin")


def compact(summary):
    records=[]
    for drives in summary.values():
        for drive,sides in drives.items():
            for side,r in sides.items():
                v=r.get("primary",{});f=v.get("fixed_input",{})
                records.append([drive,side,r["eligible"],r["classification"],r.get("weaker_direction_in_all_windows"),
                    r.get("actual_output_resolved"),r.get("worst_observed_error"),v.get("same_cut"),v.get("opposite_cut"),
                    v.get("measured"),v.get("interference"),r.get("fixed_input_change_resolved"),f.get("bare"),f.get("change"),
                    f.get("interference"),r.get("minimum_change_minus_threshold")])
    return records


def run(receipt,detail,output,raw):
    main=json.loads(receipt.read_bytes())
    if digest(detail)!=main["local_details"]["sha256"]:
        raise ValueError("The per-fit fields and primary receipt must identify the same acquisition.")
    fit=json.loads(detail.read_bytes())
    public=[];full={}
    for row in main["observations"]:
        key=f'{row["wavelength_nm"]/1000:.12f}'
        point=fit[key]["tangent"]
        summary={};full[key]={}
        floors={name:max(.005,*family["empirical_amplitude_bounds"].values()) if "empirical_amplitude_bounds" in family else float("inf")
                for name,family in row["families"].items()}
        for name,drives in MODELS.items():
            family=row["families"][name]
            grouped={drive:{s:measurements(point,name,drive,i) for i,s in enumerate(SIDES)} for drive in drives}
            hold=[v for vals in grouped[drives[-1]].values() for v in vals.values()]
            holdout_pass=len(hold)==24 and all(v["usable"] and v["prediction_error"]<=.05 for v in hold)
            summary[name]={drive:{side:summarize(vals,family["qualified"],holdout_pass,floors[name],
                                  row["comparison"]["qualified"],max(floors.values())) for side,vals in sides.items()}
                           for drive,sides in grouped.items()}
            full[key][name]=grouped
        public.append({"wavelength_nm":row["wavelength_nm"],"paths":compact(summary)})
    raw.write_text(json.dumps(full,separators=(",",":"),allow_nan=False)+"\n")
    result={"schema":"isophotonix-phase-coherent-loaded-upper-paths-v1","protocol_sha256":digest(PROTOCOL),
        "primary_receipt_sha256":digest(receipt),"source_sha256":digest(Path(__file__)),
        "per_fit_inputs_sha256":digest(detail),"private_detailed_results":{"name":raw.name,"bytes":raw.stat().st_size,"sha256":digest(raw)},
        "normalization":"Actual complex tangent input vector normalized to unit norm. Both upper input directions +y. Complex terms carry native measured phase. All power terms use squared amplitude in the same returning reference state at each specified cut.",
        "path_columns":PATH_COLUMNS,"observations":public}
    output.write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")
    counts={}
    for r in public:
        for path in r["paths"]:
            label=path[PATH_COLUMNS.index("classification")]
            counts[label]=counts.get(label,0)+1
    print("All 108 signed pathways:",counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("receipt","detail","output","raw"):parser.add_argument("--"+a,type=Path,required=True)
    args=parser.parse_args();run(args.receipt,args.detail,args.output,args.raw)
