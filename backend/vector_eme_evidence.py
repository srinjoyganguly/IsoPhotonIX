"""Review the source measurements for the finite-height step and open guide offline."""
import cmath
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile


RECORDS = {
    "p0": "vector-eme-meep-step-protocol",
    "original": "vector-eme-meep-step",
    "matched": "vector-eme-meep-matched-step",
    "geometry": "vector-eme-continuous-solids",
    "flux": "vector-eme-meep-matched-native-flux",
    "p_open": "vector-eme-meep-open-protocol",
    "open": "vector-eme-meep-open-step",
    "p_tidy": "vector-lossy-tidy-protocol",
    "tidy": "vector-lossy-tidy",
    "p_track": "vector-lossy-tidy-tracking-protocol",
    "track": "vector-lossy-tidy-tracking",
    "p_tensor": "vector-lossy-shared-tensor-protocol",
    "tensor": "vector-lossy-shared-tensor",
    "p_fine": "vector-lossy-shared-tensor-refinement-protocol",
    "fine": "vector-lossy-shared-tensor-refinement",
    "p_parity": "vector-lossy-parity-protocol",
    "parity": "vector-lossy-parity",
}
# Ongoing campaigns can be absent from an intermediate checkpoint. Their
# absence is explicitly reported in the review and the exported manifest.
OPTIONAL = {"flux", "open", "track", "p_tensor", "tensor", "p_fine", "fine", "p_parity", "parity"}


def read_records(directory):
    raw, measurements = {}, {}
    for key, name in RECORDS.items():
        path = directory / (name + ".json")
        if not path.is_file() and key in OPTIONAL:
            continue
        raw[path.name] = path.read_bytes()
        measurements[key] = json.loads(raw[path.name])
    return raw, measurements


def power(pair):
    return abs(complex(*pair)) ** 2


def step_rows(report, geometry):
    """Recompute signed-plane power and phase from the saved scattering amplitudes."""
    groups = {(g["mesh"], g["polarization"]): g for g in report["native"] if g["span_um"] == 3}
    out = []
    for row in report["comparison"]:
        pol, mesh, widths = row["polarization"], row["mesh"], row["widths_nm"]
        device = next(d for d in groups[mesh, pol]["step"] if d["widths_nm"] == widths)
        t, eme_t = (complex(*row[k]) for k in ("measured_plane_t", "EME_plane_t"))
        phase = abs(cmath.phase(t / eme_t))
        if not math.isclose(phase, row["through_phase_rad"], rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("Saved step phase disagrees with its signed reference-plane amplitudes.")
        out.append(dict(geometry=geometry, pol=pol, mesh=mesh, widths_nm=widths,
            meep_R=power(row["measured_plane_r"]), mpb_R=device["native_MPB_R"],
            eme_R=power(row["EME_plane_r"]), meep_T=abs(t)**2, eme_T=abs(eme_t)**2,
            port_phase_rad=phase, junction_phase_rad=row["junction_phase_rad"],
            uncertainty_amplitude=row["uncertainty_floor"], gates=row["gates"]))
    return out


def open_rows(report):
    rows = []
    for group in report["polarizations"]:
        for direction, row in enumerate(group["comparisons"]):
            monitor = [{"aperture_um": entry["aperture_um"],
                        "mpb_R": entry["native"]["step"][direction]["native_MPB_R"]}
                       for entry in group["apertures"]]
            rows.append(dict(pol=group["polarization"], widths_nm=row["widths_nm"],
                meep_R=power(row["Meep_at_plane_r"]), eme_R=power(row["EME_at_plane_r"]),
                mpb_R=row["native_MPB_R"], port_phase_rad=row["raw_port_phase_error_rad"],
                junction_phase_rad=row["junction_phase_error_rad"], apertures=monitor,
                mode_identity=row["mode_identity"], gates=row["gates"]))
    return rows


def tidy_rows(measurements):
    rows = []
    for group in measurements["tidy"]["cases"]:
        result = group["measurements"][0]
        checks = group.get("native_comparison", [])
        rows.append(dict(method="Single index target", mesh=group["resolution"], span_um=group["span_um"],
            offset_cells=0, neff=result["n_eff"][0], alpha_per_um=group["incremental_power_attenuation_per_um"],
            identity=checks[0]["field_overlap"] if checks else None,
            index_error=checks[0]["relative_real_index_error"] if checks else None,
            loss_error=group.get("relative_attenuation_error"), margin=None, branch=None,
            field_status=("Identified" if min(c["field_overlap"] for c in checks) >= .95 else "Withheld") if checks else "Unverified"))
    for group in measurements.get("track", {}).get("cases", []):
        row = group["measurements"][0]
        i = row["selected_candidate"]
        rows.append(dict(method="Field tracking", mesh=group["resolution"], span_um=3,
            offset_cells=group["grid_offset_cells"], neff=group["real_index"],
            alpha_per_um=group["incremental_power_attenuation_per_um"], identity=row["overlaps"][i],
            index_error=group.get("relative_real_index_error"), loss_error=group.get("relative_attenuation_error"),
            margin=row["margin"], branch=i+1, material_grid=row["material_grid"],
            field_status="Identified" if group["identity_pass"] else "Withheld"))
    for group in measurements.get("tensor", {}).get("cases", []):
        row = group["measurements"][0]
        i = row["selected_candidate"]
        rows.append(dict(method="Shared interface tensor", mesh=group["resolution"], span_um=3, offset_cells=0,
            neff=group["real_index"], alpha_per_um=group["incremental_power_attenuation_per_um"],
            identity=row["overlap"][i], index_error=group["relative_real_index_error"],
            loss_error=group["relative_attenuation_error"], margin=row["margin"], branch=i+1,
            material_grid=row["port_tensor"], field_status="Identified" if group["gates"]["identity"] else "Withheld"))
    for group in measurements.get("fine", {}).get("cases", []):
        if "measurements" not in group:
            continue
        source = group["measurements"][0]["vendor"]
        i = source["selected_candidate"]
        rows.append(dict(method="Shared interface tensor", mesh=group["resolution"], span_um=3, offset_cells=0,
            neff=group["real_index"], alpha_per_um=group["incremental_power_attenuation_per_um"],
            identity=source["overlap"][i], index_error=group["relative_real_index_error"],
            loss_error=group["relative_attenuation_error"], margin=source["margin"], branch=i+1,
            material_grid=source["port_tensor"],field_status="Identified" if group["gates"]["identity"] else "Withheld"))
    for group in measurements.get("parity", {}).get("cases", []):
        source = group["measurements"][0]
        i = source["selected_candidate"]
        rows.append(dict(method="Mirror-symmetry tracking", mesh=group["resolution"], span_um=3, offset_cells=group["grid_offset_cells"],
            neff=group["real_index"], alpha_per_um=group["incremental_power_attenuation_per_um"], identity=source["overlaps"][i],
            index_error=group["relative_real_index_error"],loss_error=group["relative_attenuation_error"], margin=source["margin"],
            branch=i+1, field_status="Identified" if group["identity_pass"] else "Withheld"))
    return rows


def summarize(measurements):
    for key in ("original", "matched"):
        if not measurements[key]["native"] or len(measurements[key]["protocol_sha256"]) != 64:
            raise ValueError("Saved step evidence is incomplete.")
    flux = measurements.get("flux", {}).get("calibrated_through", [])
    return dict(periodic=step_rows(measurements["original"], "Prism and block") +
                        step_rows(measurements["matched"], "Matched material"),
        pending_matched=measurements["matched"]["pending_groups"],
        flux_calibrated=[dict(mesh=r["mesh"], span_um=r["span_um"],pol=r["polarization"], widths_nm=r["widths_nm"],
                   field_T=r["centered_raw_T"], calibrated_T=r["calibrated_T"], mpb_T=r["independent_MPB_T"]) for r in flux],
        open=open_rows(measurements["open"]) if "open" in measurements else [],
        tidy=tidy_rows(measurements), single_target_gates=measurements["tidy"]["gates"],
        single_target_mesh=measurements["tidy"]["tidy_40_to_80"], single_target_window=measurements["tidy"]["tidy_3_to_5_um"],
        tracked_mesh=measurements.get("track", {}).get("external_mesh"),
        shared_tensor_mesh=measurements.get("tensor", {}).get("mesh"),
        shared_tensor_fine=measurements.get("fine", {}).get("changes"),
        parity_invariance=measurements.get("parity", {}).get("neutral_symmetry_control"),
        missing=[name+".json" for key,name in RECORDS.items() if key not in measurements],
        excluded_port=measurements["matched"]["excluded_port"])


def source_hashes(raw):
    return {key: hashlib.sha256(value).hexdigest() for key,value in raw.items()}


def verified_summary(raw, measurements):
    hashes = source_hashes(raw)
    protocol_hash = hashes[RECORDS["p0"]+".json"]
    if any(measurements[k]["protocol_sha256"] != protocol_hash for k in ("original","matched")):
        raise ValueError("The recorded periodic acquisition protocol differs from the supplied protocol.")
    if "track" in measurements and measurements["track"]["protocol_sha256"] != hashes[RECORDS["p_track"]+".json"]:
        raise ValueError("The saved tracking measurements reference a different protocol.")
    if "tensor" in measurements and measurements["tensor"]["protocol_sha256"] != hashes[RECORDS["p_tensor"]+".json"]:
        raise ValueError("The shared-tensor comparison references a different protocol.")
    for child, parent, protocol in (("fine","tensor","p_fine"),("parity","track","p_parity")):
        if child in measurements:
            digest = measurements[child].get("coarse_source_sha256", measurements[child].get("full_domain_sha256"))
            if digest != hashes[RECORDS[parent]+".json"] or measurements[child]["protocol_sha256"] != hashes[RECORDS[protocol]+".json"]:
                raise ValueError("The refinement source measurements or registered controls changed.")
    value = summarize(measurements)
    value["source_sha256"] = hashes
    return value


def bundle(raw, measurements):
    summary = verified_summary(raw, measurements)
    notebook = {"nbformat":4, "nbformat_minor":5,
        "metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},
        "cells":[{"id":"guide","cell_type":"markdown","metadata":{},"source":[
            "# Finite-height waveguide measurements\n",
            "Extract the archive, then run this notebook from its folder. It checks source hashes and reconstructs the measured quantities using Python's standard library. Native solvers and internet access are unnecessary for reviewing these stored measurements.\n"]},
            {"id":"review","cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":[
            "from pathlib import Path\n","from inspect_evidence import verify_archive\n",
            "report = verify_archive(Path.cwd())\n",
            "[(row['pol'], row['mesh'], row['widths_nm'], row['mpb_R'], row['eme_R']) for row in report['periodic'] if row['geometry'] == 'Matched material']"]},
            {"id":"modes","cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":[
            "[(row['method'], row['mesh'], row['neff'], row['alpha_per_um'], row['identity'], row['field_status']) for row in report['tidy']]"]}]}
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in raw.items():
            archive.writestr("measurements/"+name, data)
        archive.writestr("inspect_evidence.py", Path(__file__).read_bytes())
        archive.writestr("inspect.ipynb", json.dumps(notebook, indent=2))
        archive.writestr("summary.json", json.dumps(summary, sort_keys=True, indent=2, allow_nan=False))
        archive.writestr("README.txt", "Run python inspect_evidence.py after extracting the archive, or open inspect.ipynb.\n"
            "The measurements directory contains solver-derived reports and preregistered controls. The script verifies their SHA-256 hashes and reconstructs the stored comparison.\n"
            "A fresh native full-field acquisition requires the research solver environments and scripts from the IsoPhotonIX source repository.\n")
    return output.getvalue()


def verify_archive(folder):
    recorded = json.loads((folder/"summary.json").read_bytes())
    raw, measurements = read_records(folder/"measurements")
    review = verified_summary(raw, measurements)
    if review != recorded:
        raise ValueError("Saved output or measured source bytes differ from the recorded review.")
    return review


if __name__ == "__main__":
    print(json.dumps(verify_archive(Path(__file__).resolve().parent), indent=2, allow_nan=False))
