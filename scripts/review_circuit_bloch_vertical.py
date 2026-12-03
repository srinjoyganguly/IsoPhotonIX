"""Test vertical grid registration using the original and translated full-domain guide."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.measure_circuit_bloch import digest
from scripts.review_circuit_bloch import PROOF, qualified_samples


def review(root):
    summary=json.loads((PROOF/"circuit-bloch-comparison.json").read_bytes())
    vertical_protocol=PROOF/"circuit-bloch-vertical-protocol.json"
    fixed=json.loads((PROOF/"circuit-bloch-cell-protocol.json").read_bytes())
    meshes, ks = fixed["fixed"]["meshes_per_um"], fixed["fixed"]["k_cycles_per_um"]
    wavelength=fixed["fixed"]["wavelength_um"]
    expected={(role,m,1,k) for role in ("vertical-baseline","vertical-shifted") for m in meshes for k in ks}
    rows=qualified_samples(root/"vertical", expected)
    result=[]
    for mesh in meshes:
        old=next(r for r in summary["rows"] if r["mesh"]==mesh)
        measured={}
        for role in ("vertical-baseline","vertical-shifted"):
            sources=[rows[(role,mesh,1,k)] for k in ks]
            required_z = .5/mesh if role=="vertical-shifted" else 0.
            if any(r["vertical_protocol_sha256"]!=digest(vertical_protocol) or r["rail_y_um"]!=1.25
                   or r["rail_z_um"]!=required_z or r["z_mirror"] or r["target"]!="CPU3"
                   for r in sources):
                raise ValueError("The prism, symmetry or compute target differs from the registered control.")
            freq=np.asarray([r["late_frequency_per_um"] for r in sources])
            if not np.all(np.diff(freq)>0) or not freq[0]<1/wavelength<freq[-1]:
                raise ValueError(f"{role} r{mesh} failed the 1550 nm frequency bracket")
            n=float(np.polynomial.Polynomial.fit(freq,ks,2)(1/wavelength)*wavelength)
            linear=float(np.interp(1/wavelength,[freq[0],freq[-1]],[ks[0],ks[-1]])*wavelength)
            measured[role]=dict(frequencies_per_um=freq.tolist(),index=n,linear_index=linear,
                                source_pass=all(all(r["gates"].values()) for r in sources),
                                interpolation_pass=abs(n-linear)<=fixed["gates"]["index_linear_vs_quadratic_max"])
        unmirrored=measured["vertical-baseline"]
        shifted=measured["vertical-shifted"]
        delta=np.abs(np.array(unmirrored["frequencies_per_um"])-old["nominal"]["frequencies_per_um"])
        result.append(dict(mesh=mesh,baseline=unmirrored,shifted=shifted,unmirrored_minus_original_index=unmirrored["index"]-old["nominal"]["phase_index"],
                           max_original_frequency_error=float(np.max(delta)),reference_pass=bool(max(delta)<=.00002 and abs(unmirrored["index"]-old["nominal"]["phase_index"])<=.00065),
                           half_z_cell_change=shifted["index"]-unmirrored["index"]))
    baseline_moves=np.diff([r["baseline"]["index"] for r in result])
    shifted_moves=np.diff([r["shifted"]["index"] for r in result])
    maximum_ratio=float(max(abs(shifted_moves))/max(abs(baseline_moves)))
    sources_pass=all(r["reference_pass"] and all(r[s]["source_pass"] and r[s]["interpolation_pass"] for s in ("baseline","shifted")) for r in result)
    threshold=summary["index_budget"]
    archive=PROOF/"circuit-bloch-vertical-native.json.gz"
    archive.write_bytes(gzip.compress((json.dumps(list(rows.values()),sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode(),mtime=0))
    output=dict(schema="isophotonix-bloch-vertical-phase-registration-v1",wavelength_um=wavelength,
                protocol_sha256=digest(vertical_protocol),lateral_record_sha256=digest(PROOF/"circuit-bloch-comparison.json"),
                native_receipts_sha256=digest(archive),native_stages=len(rows),meep_steps=sum(r["steps"] for r in rows.values()),
                native_wall_seconds=sum(r["wall_seconds"] for r in rows.values()),rows=result,all_source_and_baseline_gates_pass=sources_pass,
                baseline_mesh_index_changes=baseline_moves.tolist(),shifted_mesh_index_changes=shifted_moves.tolist(),
                largest_mesh_step_ratio=maximum_ratio,
                sensitivity_pass=bool(sources_pass and sum(abs(r["half_z_cell_change"])>=threshold for r in result)>=2),
                vertical_dominance_pass=bool(sources_pass and (maximum_ratio<=.5 or (np.prod(shifted_moves)>0 and maximum_ratio<=1))),
                continuum_qualified=False)
    (PROOF/"circuit-bloch-vertical-comparison.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(review(parser.parse_args().root),indent=2))
