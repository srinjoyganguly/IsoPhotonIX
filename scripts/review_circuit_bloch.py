"""Qualify the fixed-k native circuit guide against independent travelling fields."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.measure_circuit_bloch import digest

PROOF = Path("docs/verification")


def qualified_samples(folder, expected):
    rows = {}
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text())
        key = (row["role"], row["mesh"], row["periods"], row["k_cycles_per_um"])
        if key in rows or digest(path.with_suffix(".npz")) != row["raw_sha256"]:
            raise ValueError(f"Duplicate or altered native acquisition {path.name}")
        if row["protocol_sha256"] != digest(PROOF/"circuit-bloch-cell-protocol.json"):
            raise ValueError(f"The protocol identity changed in {path.name}")
        rows[key] = row
    if set(rows) != expected:
        raise ValueError(f"Missing or extra acquisitions: {set(rows) ^ expected}")
    return rows


def summarize(root):
    protocol = json.loads((PROOF/"circuit-bloch-cell-protocol.json").read_text())
    gates = protocol["gates"]
    meshes = protocol["fixed"]["meshes_per_um"]
    ks = protocol["fixed"]["k_cycles_per_um"]
    wavelength = protocol["fixed"]["wavelength_um"]
    f0 = 1/wavelength
    kcenter = ks[1]
    homogeneous = {("homogeneous",m,p,kcenter) for m in meshes for p in (1,2)}
    device = {(r,m,1,k) for r in ("nominal","shifted") for m in meshes for k in ks}
    device |= {("nominal",m,2,kcenter) for m in meshes}
    base = qualified_samples(root, homogeneous | device)
    corrected = qualified_samples(root/"homogeneous-holdout",homogeneous)
    if not all(r.get("holdout_sha256")==digest(PROOF/"circuit-bloch-homogeneous-holdout.json") for r in corrected.values()):
        raise ValueError("A homogeneous holdout is missing its registered identity.")
    travel = json.loads((PROOF/"hierarchy-travelling-phase.json").read_text())
    rows = []
    for m in meshes:
        pair = [base[("nominal",m,p,kcenter)]["late_frequency_per_um"] for p in (1,2)]
        hom_pair = [corrected[("homogeneous",m,p,kcenter)] for p in (1,2)]
        measured = [next(ch["late_Ey_index"] for ch in s["channels"] if ch["wavelength_um"]==wavelength)
                    for s in travel["stages"] if s["mesh"]==m]
        if len(measured) != 2:
            raise ValueError("Both separately acquired travelling directions are required.")
        results = {}
        for role in ("nominal","shifted"):
            measured_samples = [base[(role,m,1,k)] for k in ks]
            fs = np.asarray([r["late_frequency_per_um"] for r in measured_samples])
            if not np.all(np.diff(fs)>0) or not fs[0] < f0 < fs[2]:
                raise ValueError(f"{role} r{m} did not bracket the target frequency.")
            coeff = np.polynomial.Polynomial.fit(fs,ks,2)
            linear = float(np.interp(f0,[fs[0],fs[2]],[ks[0],ks[2]])*wavelength)
            quadratic = float(coeff(f0)*wavelength)
            results[role] = dict(frequencies_per_um=fs.tolist(),phase_index=quadratic,
                                 end_samples_only_linear_index=linear,
                                 interpolation_delta=abs(quadratic-linear),
                                 input_gates_pass=all(all(r["gates"].values()) for r in measured_samples),
                                 interpolation_pass=abs(quadratic-linear)<=gates["index_linear_vs_quadratic_max"])
        n = results["nominal"]["phase_index"]
        phase = [2*np.pi*19*(n-nr)/wavelength for nr in measured]
        rows.append(dict(mesh=m,nominal=results["nominal"],translated=results["shifted"],
                         guide_one_two_cell_delta_per_um=abs(pair[1]-pair[0]),
                         guide_repeat_pass=(abs(pair[1]-pair[0])<=gates["one_vs_two_cell_center_frequency_per_um"]
                                            and all(base[("nominal",m,2,kcenter)]["gates"].values())),
                         homogeneous_first_pass=all(all(base[key]["gates"].values()) for key in homogeneous if key[1]==m),
                         homogeneous_holdout_pass=all(all(j["gates"].values()) for j in hom_pair),
                         homogeneous_holdout_analytic_max_error=max(abs(j["yee_expected_per_um"]-j["late_frequency_per_um"]) for j in hom_pair),
                         homogeneous_holdout_repeat_delta=abs(hom_pair[1]["late_frequency_per_um"]-hom_pair[0]["late_frequency_per_um"]),
                         travelling_Ey_phase_indices=measured,phase_error_over_19um_rad=phase,
                         phase_budget_pass=bool(max(map(abs,phase))<=gates["travel_phase_error_at_19um_rad"]),
                         half_y_cell_index_change=results["shifted"]["phase_index"]-n))
    source_rows=[dict(campaign="original",**v) for v in base.values()] + [dict(campaign="homogeneous-holdout",**v) for v in corrected.values()]
    payload=(json.dumps(source_rows,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()
    archive=PROOF/"circuit-bloch-native-frequencies.json.gz"
    archive.write_bytes(gzip.compress(payload,mtime=0))
    budget=gates["travel_phase_error_at_19um_rad"]*wavelength/(2*np.pi*19)
    records_ok=all(r["nominal"]["input_gates_pass"] and r["nominal"]["interpolation_pass"] and r["guide_repeat_pass"]
                   and r["homogeneous_holdout_pass"] and r["homogeneous_holdout_repeat_delta"] <= gates["one_vs_two_cell_center_frequency_per_um"]
                   and r["phase_budget_pass"] for r in rows)
    translation_fits=all(r["translated"]["input_gates_pass"] and r["translated"]["interpolation_pass"] for r in rows)
    report=dict(schema="isophotonix-bloch-circuit-propagation-comparison-v1",
                wavelength_um=wavelength,rows=rows,accepted_native_recovery_by_mesh=records_ok,
                index_budget=float(budget),translation_inputs_pass=translation_fits,
                count_translation_above_budget=sum(abs(r["half_y_cell_index_change"])>=budget for r in rows),
                translation_sensitivity_qualified=bool(translation_fits and sum(abs(r["half_y_cell_index_change"])>=budget for r in rows)>=2),
                original_homogeneous_failures=sum(not all(r["gates"].values()) for k,r in base.items() if k[0]=="homogeneous"),
                raw_traces_sha256_by_case=archive.name,native_receipt_archive_sha256=digest(archive),native_stage_count=len(source_rows),
                total_meep_steps=sum(r["steps"] for r in source_rows),total_native_wall_seconds=sum(r["wall_seconds"] for r in source_rows),
                travelling_receipt_sha256=digest(PROOF/"hierarchy-travelling-phase.json"))
    (PROOF/"circuit-bloch-comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    result=summarize(parser.parse_args().root)
    print(json.dumps(result,indent=2))
