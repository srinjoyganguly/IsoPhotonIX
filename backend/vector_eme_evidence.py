"""Review the source measurements for the finite-height step and open guide offline."""
import cmath
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile
import zlib


# The running service and the exported reviewer must use the same implementation,
# even when a developer updates the checkout while an existing service is live.
REVIEWER_SOURCE = Path(__file__).read_bytes()
PORTABLE_ROOT = Path(__file__).resolve().parents[1]/"examples"/"weak-guided-port"
PORTABLE_HASHES = {
    "numerical-sources.json.gz": "a65fb197bb64b04db384b484150380af4b654490191e073bee267a0a1d30fdbc",
    "open-r24.json": "6a4855106765fcaeeb5e952c1e6cbb5dd801642b8880185762bb14b7d3ee927c",
    "recovered-r20.json": "f1109fb9eae0cf9d47bc00631218faafb3de5087998e894ddd5668b305f5aba6",
    "replay.ipynb": "fc02d37ad0c1d2f7918077f97cffaed3a14604c47777b4b365a833d83247fd90",
    "replay.py": "55a86a40483abb8b905e4f598953198395fedc3205204333481aec33edbe9669"
}
PORTABLE_FILES = tuple(PORTABLE_HASHES)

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
    "p_cluster": "vector-lossy-cluster-protocol",
    "cluster": "vector-lossy-cluster",
    "p_track": "vector-lossy-tidy-tracking-protocol",
    "track": "vector-lossy-tidy-tracking",
    "p_tensor": "vector-lossy-shared-tensor-protocol",
    "tensor": "vector-lossy-shared-tensor",
    "p_fine": "vector-lossy-shared-tensor-refinement-protocol",
    "fine": "vector-lossy-shared-tensor-refinement",
    "p_weak_window": "vector-eme-near-cutoff-window-protocol",
    "weak_window": "vector-eme-near-cutoff-window",
    "p_recovery": "vector-eme-open-port-identity-protocol",
    "recovery": "vector-eme-open-port-identity",
    "p_weak_tidy": "vector-eme-third-tidy-protocol",
    "weak_tidy": "vector-eme-third-tidy",
    "p_launch_mesh": "vector-eme-third-meep-source-refinement-protocol",
    "launch_mesh": "vector-eme-third-meep-source-refinement",
    "p_launch": "vector-eme-third-meep-source-protocol",
    "launch_460": "vector-eme-third-meep-source-460",
    "launch_500": "vector-eme-third-meep-source-500",
    "straight_500": "vector-eme-third-meep-straight-500",
    "p_radiation": "vector-eme-open-radiation-basis-protocol",
    "radiation": "vector-eme-open-radiation-basis",
    "p_wide_radiation": "vector-eme-wide-angle-protocol",
    "wide_radiation": "vector-eme-wide-angle",
    "p_sector_radiation": "vector-eme-mirror-sector-protocol",
    "sector_radiation": "vector-eme-mirror-sector",
    "weak_reciprocity": "vector-eme-third-reciprocity",
    "p_complete_radiation": "vector-eme-radiation-completeness-protocol",
    "complete_radiation": "vector-eme-radiation-completeness",
    "p_junction_bound": "vector-eme-junction-lower-bound-protocol",
    "junction_bound": "vector-eme-junction-lower-bound",
    "p_matched_weak": "vector-eme-matched-third-r32-protocol",
    "matched_weak": "vector-eme-matched-third-r32",
    "fine_straight_460": "vector-eme-third-meep-straight-460-r32",
    "fine_straight_500": "vector-eme-third-meep-straight-500-r32",
    "fine_weak_step": "vector-eme-third-meep-step-r32",
    "p_default": "vector-lossy-default-refinement-protocol",
    "default": "vector-lossy-default-refinement",
    "p_parity": "vector-lossy-parity-protocol",
    "parity": "vector-lossy-parity",
}
# Ongoing campaigns can be absent from an intermediate checkpoint. Their
# absence is explicitly reported in the review and the exported manifest.
OPTIONAL = {"p_cluster", "cluster", "p_wide_radiation", "wide_radiation", "p_sector_radiation", "sector_radiation", "weak_reciprocity", "p_complete_radiation", "complete_radiation", "p_junction_bound", "junction_bound", "p_matched_weak", "matched_weak", "fine_straight_460", "fine_straight_500", "fine_weak_step", "flux", "open", "track", "p_tensor", "tensor", "p_fine", "fine", "p_parity", "parity", "p_default", "default", "p_weak_window", "weak_window", "p_recovery", "recovery", "p_weak_tidy", "weak_tidy", "p_radiation", "radiation", "p_launch", "launch_460", "launch_500", "straight_500", "p_launch_mesh", "launch_mesh"}


# Preserve the byte-exact original JSONs for offline scientists while keeping the installed package compact.
PACKED_MEASUREMENTS = {
    'vector-eme-radiation-completeness.json': (56981, 'dfb68bd97cffee7d9cbcd16f9a7d8ef8f24147f04139c614ee54b6cab74d73f8'),
    'vector-eme-junction-lower-bound.json': (20166, 'ca07585e2a7c6c0348e0042a1c5686bf826777ad17e4e2889b881b1673eb3506'),
    'vector-eme-open-radiation-basis.json': (44387, '274cfb245cc977c91bfe106a0b120677e1427106f4c7b7e1792b670f6cb9e987'),
    'vector-eme-open-port-identity.json': (16263, '86d3ddab4270ddea0b729a71063bc157621680371cf5af25d3adc1bab135bfea'),
    'vector-eme-continuous-solids.json': (15778, '9d2ca20a68b1e3a549076d87767787440ea62383fffae69ae0070e20ce9deb02'),
    'vector-eme-meep-step.json': (54828, 'ccefd39af6df282be371c8d8715a677030cf63476ecae1011072d9a9bc8cd777'),
    'vector-eme-meep-matched-step.json': (54642, '8e6e63636413b3d08ffe8f667821a1b766599e79573079eb7610249ab54146ae'),
    'vector-eme-meep-open-step.json': (63959, '836d3b9ca04c1c5d5c70d671d72cf61229dd2b07aacb63e76bd308625196b081'),
    'vector-eme-mirror-sector.json': (108435, 'a19e0d4213a792a45b721caa586726664362740c10f6f37b46a2bb351e2d481b'),
    'vector-eme-wide-angle.json': (117139, 'ab3ad140cb113cfa2d93f88c15c4d9c8b87b9f9143a0cd67299e7dacc29fea8b'),
}


def original_measurement_bytes(path):
    spec=PACKED_MEASUREMENTS.get(path.name)
    if spec is None:
        return path.read_bytes()
    size,expected=spec
    packed=path.with_suffix(".json.gz")
    if packed.is_file():
        if packed.stat().st_size>size+1024:
            raise ValueError("Packed optical evidence exceeds its registered compressed-size bound.")
        try:
            with gzip.open(packed,"rb") as stream:
                data=stream.read(size+1)
        except (OSError,EOFError,zlib.error) as exc:
            raise ValueError("The packed native optical record cannot be decoded.") from exc
        if path.is_file() and path.read_bytes()!=data:
            raise ValueError("Local plain and packed optical measurements disagree.")
    else:
        if path.stat().st_size!=size:
            raise ValueError("The measured source bytes changed length.")
        data=path.read_bytes()
    if len(data)!=size or hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError("Decoded optical evidence differs from its original measured bytes.")
    return data


def read_records(directory):
    raw, measurements = {}, {}
    for key, name in RECORDS.items():
        path = directory / (name + ".json")
        if not path.is_file() and not (path.name in PACKED_MEASUREMENTS and path.with_suffix(".json.gz").is_file()) and key in OPTIONAL:
            continue
        raw[path.name] = original_measurement_bytes(path)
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
            plane_coefficients={k: row[k] for k in ("measured_plane_r","EME_plane_r","measured_plane_t","EME_plane_t")},
            port_phase_rad=phase, signed_through_phase_delta_rad=cmath.phase(t / eme_t),
            junction_phase_rad=row["junction_phase_rad"],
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

    def add(group, method, indices, *, field_status, identity, margin=None, branch=None, material=None):
        # Power attenuation follows exp(-2 k0 Im(n) x); subtract the measured
        # lossless leakage before assigning an attenuation increment to silicon.
        alpha = (4*math.pi/1.55) * (indices[1][1] - indices[0][1])
        if not math.isclose(alpha, group["incremental_power_attenuation_per_um"], rel_tol=1e-9, abs_tol=1e-13):
            raise ValueError("Recorded silicon loss is inconsistent with its signed complex indices.")
        rows.append(dict(method=method, mesh=group["resolution"], span_um=group.get("span_um", 3),
            offset_cells=group.get("grid_offset_cells", 0), neff=indices[0][0],
            neff_by_extinction=indices, alpha_per_um=alpha, identity=identity, field_status=field_status,
            index_error=group.get("relative_real_index_error"), loss_error=group.get("relative_attenuation_error"),
            margin=margin, branch=branch, material_grid=material))

    for group in measurements["tidy"]["cases"]:
        checks = group.get("native_comparison", [])
        identity = min(c["field_overlap"] for c in checks) if checks else None
        status = "Identified" if identity is not None and identity >= .95 else "Withheld"
        annotated = dict(group,relative_real_index_error=checks[0]["relative_real_index_error"] if checks else None)
        add(annotated,"Single index target",[m["n_eff"] for m in group["measurements"]],
            identity=identity,field_status=status if checks else "Unverified")

    for result in measurements.get("default", {}).get("cases", []):
        external=[r["external_n"] for r in result["observations"]]
        row=next((r for r in rows if r["mesh"]==result["resolution"] and r["span_um"]==3),None)
        if row is None:
            group=dict(resolution=result["resolution"],incremental_power_attenuation_per_um=result["external_alpha_per_um"])
            add(group,"Single index target",external,identity=None,field_status="Unverified")
            row=rows[-1]
        if row["neff_by_extinction"]!=external or not math.isclose(row["alpha_per_um"],result["external_alpha_per_um"],rel_tol=1e-10):
            raise ValueError("The finer field audit refers to different stored external complex indices.")
        row.update(identity=min(o["normalized_EH_overlap"] for o in result["observations"]),
                   field_status="Identified" if result["gates"]["identity"] else "Withheld",
                   index_error=result["relative_index_difference"],loss_error=result["relative_attenuation_difference"])
    rows.sort(key=lambda row:(row["mesh"],row["span_um"]))
    studies = (("track","Field tracking"),("tensor","Shared interface tensor"),
               ("fine","Shared interface tensor"),("parity","Mirror-symmetry tracking"))
    for key, method in studies:
        for group in measurements.get(key, {}).get("cases", []):
            if "measurements" not in group:
                continue
            pair = group["measurements"]
            if key == "fine":
                pair = [m["vendor"] for m in pair]
            source = pair[0]
            selected = source["selected_candidate"]
            index_key = "n_complex" if key == "track" else "n_eff"
            score_key = "overlap" if key in ("tensor","fine") else "overlaps"
            indices = [m[index_key][m["selected_candidate"]] for m in pair]
            passing = group["gates"]["identity"] if key in ("tensor","fine") else group["identity_pass"]
            selected_overlaps = []
            for m in pair:
                scores = m[score_key]
                index = m["selected_candidate"]
                ranked = sorted(scores, reverse=True)
                margin = ranked[0] - ranked[1]
                if (scores[index] != ranked[0] or not math.isclose(margin, m["margin"], abs_tol=1e-12)
                        or m["identity_pass"] != (ranked[0] >= .95 and margin >= .05)):
                    raise ValueError("The selected candidate disagrees with the recorded electric/magnetic field identity.")
                selected_overlaps.append(scores[index])
            if passing and not all(m["identity_pass"] for m in pair):
                raise ValueError("Both extinction fields must identify the target mode to assign its attenuation.")
            add(group,method,indices,identity=min(selected_overlaps), margin=min(m["margin"] for m in pair), branch=selected+1,
                material=source.get("material_grid",source.get("port_tensor")),
                field_status="Identified" if passing else "Withheld")
    for row in rows:
        row["mode_assigned_alpha_per_um"] = row["alpha_per_um"] if row["field_status"] == "Identified" else None
    return rows


def cluster_rows(records, hashes):
    cluster = records.get("cluster")
    if cluster is None:
        return []
    if (cluster["protocol_sha256"] != hashes[RECORDS["p_cluster"]+".json"]
            or cluster["original_protocol_sha256"] != hashes[RECORDS["p_track"]+".json"]):
        raise ValueError("The candidate span uses a different registered field experiment.")
    original = {(g["resolution"], g["grid_offset_cells"], m["config"]["extinction"]): m
                for g in records["track"]["cases"] for m in g.get("measurements", [])}
    rows = []
    seen = set()
    for sample in cluster["cases"]:
        key = (sample["resolution"], sample["offset_cells"], sample["extinction"])
        field = original.get(key)
        if (key in seen or field is None or field["fields_sha256"] != sample["original_fields_sha256"]
                or field["native_tracking_source_sha256"] != sample["native_fields_sha256"]):
            raise ValueError("The candidate span lost its original stored electric/magnetic fields.")
        seen.add(key)
        parts = (sample["electric"], sample["magnetic"])
        bound = sum(p["SVD_projection"] for p in parts)/2
        best = max(field["overlaps"])
        independent = all(p["rank"] == p["columns"] == 4 for p in parts)
        agreement = max(abs(p["SVD_projection"]-p[name]) for p in parts for name in ("QR_projection","rotated_projection"))
        if (not math.isclose(sample["relaxed_EH_upper_bound"], bound, abs_tol=1e-12) or
                not math.isclose(sample["best_original_overlap"], best, abs_tol=1e-12) or best > bound + 1e-10 or
                sample["rotation_excluded"] != (independent and agreement <= 1e-9 and bound < .95)):
            raise ValueError("The reported modal rotation decision disagrees with its measured projection bound.")
        rows.append(dict(mesh=key[0], offset_cells=key[1], extinction=key[2],
                         best_candidate=best, upper_bound=bound, rotation_excluded=sample["rotation_excluded"]))
    if cluster["missing"] or len(seen) != 10 or seen != set(original):
        raise ValueError("The candidate span must include the ten original extinction and grid settings.")
    return rows


def radiation_rows(records):
    measured=records.get("radiation")
    if measured is None:
        return []
    recovered={r["window_um"]:r["arrays_sha256"] for r in records["recovery"]["cases"]}
    rows=[]
    for window in measured["measured"]:
        span=window["window_um"]
        if window["external_fields_sha256"]!=recovered[span] or [r["auxiliary"] for r in window["steps"]]!=[0,2,4,8]:
            raise ValueError("The radiation study requires its original physical terminal fields and registered basis sizes.")
        for sample in window["steps"]:
            residual=sample.get("continuity")
            if residual is not None and len(residual)!=6:
                raise ValueError("The measured interface needs exactly six physical inputs.")
            rows.append(dict(window_um=span,auxiliary=sample["auxiliary"],
                third_left=residual[2] if residual else None,third_right=residual[5] if residual else None,
                status=sample.get("unavailable") or ("Pass" if all(sample["gates"][p]["continuity"] for p in (2,5)) else "Continuity failed")))
    return rows


def check_straight(test):
    point=next(m for m in test["measurements"] if m["aperture_um"]==5.)
    identity=min(min(point["incident_and_output_mpb_field_overlaps"]),
                 min(v[2] for v in point["input_and_output_EME_mode_overlaps"]))
    admitted=(abs(point["through_power"]-1)<=.02 and point["negative_incident_ratio"]<=.02
              and point["relative_temporal_complex_change"]<=.005 and min(point["native_mode_fraction"])>=.98
              and identity>=.95 and test["aperture_4_to_5_complex_delta"]<=.01)
    if test["physical_purity_gate"]!=admitted:
        raise ValueError("The independent straight decision contradicts its native power, identity or temporal controls.")
    return point


def third_launch_rows(records, hashes):
    rows=[]
    for width in (460,500):
        key=f"launch_{width}"
        if key not in records:
            continue
        run=records[key]
        if run["sources"]["protocol"]!=hashes[RECORDS["p_launch"]+".json"] or width!=round(run["sources"]["width_um"]*1000):
            raise ValueError("The native third-mode launch lost its original protocol or material width.")
        candidates=run["candidates"]
        if len(candidates)!=2 or [b["band"] for b in candidates]!=[1,2]:
            raise ValueError("The independent source requires both native bands.")
        for i,candidate in enumerate(candidates):
            scores=candidate["overlap"]
            margin=min(row[2]-max(*row[:2],candidates[1-i]["overlap"][j][2]) for j,row in enumerate(scores))
            admitted=(min(row[2] for row in scores)>=.95 and margin>=.05 and candidate["group_velocity"]>0
                      and abs(candidate["frequency"]*records["p0"]["wavelength_um"]-1)<=1e-5
                      and candidate["real_n"]>math.sqrt(records["p0"]["epsilon_cladding"]))
            if candidate["admitted"]!=admitted:
                raise ValueError("Native source admission contradicts its measured field, flux, frequency or light line.")
        band=max(candidates,key=lambda b:min(v[2] for v in b["overlap"]))
        row=dict(width_nm=width,real_n=band["real_n"],overlap=min(v[2] for v in band["overlap"]),admitted=band["admitted"],
                 straight_purity=None,straight_through=None,straight_ok=None)
        if width==500 and "straight_500" in records:
            test=records["straight_500"]
            if test["physical_source_sha256"]!=hashes[RECORDS[key]+".json"]:
                raise ValueError("The propagated fields came from a different independent source.")
            point=check_straight(test)
            row.update(straight_purity=point["native_mode_fraction"][-1],straight_through=point["through_power"],straight_ok=test["physical_purity_gate"])
        rows.append(row)
    return rows


def source_mesh_rows(records, hashes):
    campaign=records.get("launch_mesh")
    if campaign is None:
        return []
    protocol=hashes[RECORDS["p_launch_mesh"]+".json"]
    if campaign["protocol_sha256"]!=protocol or not math.isclose(campaign["cladding_index"]**2, records["p0"]["epsilon_cladding"]):
        raise ValueError("The refined third port lost the original source protocol or cladding light line.")
    rows=[]
    for sample in campaign["cases"]:
        width=sample["width_nm"];mesh=sample["mesh"];span=sample["span_um"];native=sample["native"]
        if mesh==24 and span==6.:
            if native["baseline_sha256"]!=hashes[RECORDS[f"launch_{width}"]+".json"]:
                raise ValueError("The source cutoff survey has a different baseline source.")
        else:
            binding=native["binding"]
            if (binding["core_width_nm"],binding["resolution"],binding["span_um"],binding["protocol"])!=(width,mesh,span,protocol):
                raise ValueError("The resolved source uses a different semiconductor, mesh, aperture or protocol.")
        candidate,=[r for r in native["candidates"] if r["band"]==sample["band"]]
        overlap=min(o[2] for o in candidate["overlap"])
        surplus=candidate["real_n"]-campaign["cladding_index"]
        if not math.isclose(surplus,sample["light_line_surplus"],abs_tol=1e-12) or sample["admitted"]!=candidate["admitted"]:
            raise ValueError("The reported cutoff or launch decision differs from the actual native source.")
        rows.append(dict(width_nm=width,mesh=mesh,span_um=span,aperture_um=sample["aperture_um"],real_n=candidate["real_n"],
                         light_line_surplus=surplus,E_H_overlap=overlap,admitted=sample["admitted"]))
    if len(rows)!=8 or len({(r["width_nm"],r["mesh"],r["span_um"]) for r in rows})!=8:
        raise ValueError("The two original widths, apertures and material meshes are incomplete.")
    return rows


def junction_bound_rows(records,hashes):
    study=records.get("junction_bound")
    if study is None:
        return []
    for key,filename in (("protocol_sha256","p_junction_bound"),("matched_EME_sha256","matched_weak"),("radiation_basis_sha256","radiation")):
        if study[key]!=hashes[RECORDS[filename]+".json"]:
            raise ValueError("The field-space lower bound uses a different outgoing basis or protocol.")
    rows=[]
    for case in study["cases"]:
        if (case["rank"]!=case["columns"] or case["max_QR_SVD_error"]>1e-9 or
            case["max_relative_orthogonality_error"]>1e-10 or len(case["physical_inputs"])!=6):
            raise ValueError("The independently computed full-rank field-space bound failed verification.")
        for port in case["physical_inputs"]:
            if port["best_possible"]>port["reciprocal"]+1e-9 or port["gate_attainable"]!=(port["best_possible"]<=.10):
                raise ValueError("The reported lower bound contradicts its attainable continuity.")
        weak=[p for p in case["physical_inputs"] if p["mode"]==3]
        if [p["input_width_nm"] for p in weak]!=[500,460]:
            raise ValueError("The lower bound is missing a physical weak input.")
        for port in weak:
            for part in port["irreducible_mismatch"].values():
                if min(part.values())<0 or not math.isclose(sum(part.values()),1.,abs_tol=1e-9):
                    raise ValueError("The irreducible field residual is missing a physical component or region.")
        rows.append(dict(mesh=case["mesh"],span_um=case["window_um"],pml_um=case["PML_um"],auxiliary=case["auxiliary"],
                         bounds=[g["best_possible"] for g in weak],
                         outer_cladding=[g["irreducible_mismatch"]["by_region"]["outer_cladding"] for g in weak],
                         pml_fraction=[g["irreducible_mismatch"]["by_region"]["PML"] for g in weak]))
    extension=records.get("complete_radiation")
    if extension is not None:
        if (extension["protocol_sha256"]!=hashes[RECORDS["p_complete_radiation"]+".json"] or
                extension["original_native_radiation_source_sha256"]!=hashes[RECORDS["radiation"]+".json"]):
            raise ValueError("The complete radiation pool uses different native candidate fields or admission controls.")
        for window in extension["windows"]:
            parity=window["signed_yz_mirror_overlaps"]
            if [len(side)-3 for side in parity]!=window["admitted_by_side"]:
                raise ValueError("The admitted radiation pool is missing a measured transverse field.")
            for step in window["steps"]:
                if "planes" not in step:
                    continue
                count=step["auxiliary"]
                sector=[]
                for side in parity:
                    signs=side[2]
                    sector.append(sum(all(abs(v)>=.95 and v*w>0 for v,w in zip(pair,signs))
                                      for pair in side[3:3+count]) if min(map(abs,signs))>=.95 else None)
                if sector!=step["matching_weak_sector"]:
                    raise ValueError("The reported auxiliary mirror sector differs from the signed native fields.")
                key=(20,window["span_um"],count)
                case=next((r for r in rows if (r["mesh"],r["span_um"],r["auxiliary"])==key),None)
                weak=[p for p in step["field_bounds"] if p["mode"]==3]
                if case is None:
                    case=dict(mesh=20,span_um=window["span_um"],pml_um=.75,auxiliary=count,
                        bounds=[p["best_possible"] for p in weak],
                        outer_cladding=[p["irreducible_mismatch"]["by_region"]["outer_cladding"] for p in weak],
                        pml_fraction=[p["irreducible_mismatch"]["by_region"]["PML"] for p in weak])
                    rows.append(case)
                if any(not math.isclose(a,b["best_possible"],abs_tol=1e-9) or
                           b["best_possible"]>b["reciprocal"]+1e-9 or b["gate_attainable"]!=(b["best_possible"]<=.10)
                       for a,b in zip(case["bounds"],weak)):
                    raise ValueError("The enlarged radiation-basis lower bound no longer matches its physical port.")
                case["matching_weak_sector"]=sector
    return rows


def sector_radiation_rows(records,hashes,*,wide=False):
    key="wide_radiation" if wide else "sector_radiation"
    study=records.get(key)
    if study is None:
        return []
    if (study["protocol_sha256"]!=hashes[RECORDS["p_"+key]+".json"] or
            study.get("previous_sector_sha256",study.get("previous_pool_sha256"))!=hashes[RECORDS["sector_radiation" if wide else "complete_radiation"]+".json"]):
        raise ValueError("The symmetry-targeted fields no longer reference their original native radiation pool.")
    rows=[]
    for window in study["windows"]:
        admitted=[]
        for side in window["candidate_measurements"]:
            for state in side:
                computed=dict(below_light=state["n"][0]<records["launch_mesh"]["cladding_index"],positive=state["native_power"]>0,
                    eigen=state["full_eigen_residual"]<=1e-7,pml=state["pml"]<=.5,passive=-state["n"][1]*2*math.pi/1.55*20<=1e-5,
                    novel=state["max_overlap"]<.99,parity=min(state["physical_parity"])>=.95,
                    invariant=state["operator"]["full_operator_invariance_error"]<=1e-10)
                if computed!=state["gates"] or state["accepted"]!=all(computed.values()):
                    raise ValueError("A targeted radiation admission differs from its signed field, flux or full Maxwell residual.")
            admitted.append(sum(v["accepted"] for v in side))
        if admitted!=window["new_admitted_per_side"]:
            raise ValueError("Missing accepted physical radiation states.")
        for step in window["measurements"]:
            if "field_bounds" not in step:continue
            ports=[r for r in step["field_bounds"] if r["mode"]==3]
            rows.append(dict(campaign="Wide angles" if wide else "Near cutoff",span_um=window["span_um"],admitted=admitted,new_modes=step["new_modes"],
                   residual=[r["reciprocal"] for r in ports],bound=[r["best_possible"] for r in ports],
                   original_auxiliary=window["original_common_auxiliary"]))
    return rows


def reciprocity_rows(records,hashes):
    study=records.get("weak_reciprocity")
    if study is None:
        return []
    if (study["step_sha256"]!=hashes[RECORDS["fine_weak_step"]+".json"] or
            study["matched_EME_sha256"]!=hashes[RECORDS["matched_weak"]+".json"] or
            study["reference_planes_um"]!=[-1.25,1.25]):
        raise ValueError("Lorentz reciprocity refers to a different port, plane or native device.")
    rows=[]
    for item in [*study["native_apertures"],study["EME"]]:
        left,right,t,back=[complex(*item[k]) for k in ("C500","C460","forward_t","reverse_t")]
        a,b=right*t,left*back
        weighted=abs(a-b)/max(abs(a),abs(b))
        if not math.isclose(weighted,item["relative_complex_CS_asymmetry"],abs_tol=1e-12):
            raise ValueError("The reciprocal transfer differs from its signed unconjugated electric/magnetic flux.")
        rows.append(dict(method="Meep" if "aperture_um" in item else "EME",aperture_um=item.get("aperture_um"),
                         raw_complex_difference=abs(t-back),weighted_relative_difference=weighted,weighted_phase_rad=cmath.phase(a/b)))
    return rows


def refined_weak_rows(records, hashes):
    """Bind each independent straight and signed step to its native source, basis and planes."""
    straights=[]
    for width in (460,500):
        study=records.get(f"fine_straight_{width}")
        if study is None:
            continue
        source=next(c for c in records["launch_mesh"]["cases"] if
                    (c["width_nm"],c["mesh"],c["span_um"])==(width,32,6.))
        original=(json.dumps(source["native"],indent=2,allow_nan=False)+"\n").encode()
        if study["physical_source_sha256"]!=hashlib.sha256(original).hexdigest():
            raise ValueError("The refined straight uses a different native launch.")
        point=check_straight(study)
        straights.append(dict(width_nm=width,steps=study["actual_steps"],cpu_seconds=study["cpu_wall_s"],
                              physical_planes_um=study["physical_reference_planes"],through_power=point["through_power"],
                              native_purity=point["native_mode_fraction"][-1],qualified=study["physical_purity_gate"]))
    matched=records.get("matched_weak")
    junction=[]
    if matched is not None:
        registration=hashes[RECORDS["p_matched_weak"]+".json"]
        if matched["protocol_sha256"]!=registration or matched["grid"]!=[192,192] or len(matched["native_modes"])!=6:
            raise ValueError("The matched open junction requires its original registered grid and six physical ports.")
        for mode in matched["native_modes"]:
            binding=mode["binding"]
            if binding["protocol_sha256"]!=registration or binding["original_fields_sha256"]!=matched["original_matrix_sha256"]:
                raise ValueError("A transverse field uses a different original mesh or guide.")
        for step in matched["measured"]:
            if "continuity" not in step:
                continue
            for index,width in ((2,500),(5,460)):
                checks=step["port_checks"][index]
                residual=step["continuity"][index]
                if checks["continuity"]!=(residual<=.10):
                    raise ValueError("The reported junction validity disagrees with its measured E/H continuity.")
                junction.append(dict(half_length_um=step["plane_um"],width_nm=width,continuity=residual,
                                      complex_through_mesh_change=checks["through_delta"],continuity_pass=checks["continuity"]))
    interference=records.get("fine_weak_step")
    scattering=[]
    if interference is not None:
        if (interference["signed_reference_planes_um"]!=[-1.25,1.25] or
                interference["matched_EME_sha256"]!=hashes[RECORDS["matched_weak"]+".json"] or
                interference["source_factorial_sha256"]!=hashes[RECORDS["launch_mesh"]+".json"]):
            raise ValueError("The refined Meep devices and matched EME study have different physical references.")
        if len(straights)!=2:
            raise ValueError("Both independent straight references are required for the bilateral measurement.")
        for straight in straights:
            width=straight["width_nm"]
            source=interference["native_straights"][str(width)]
            if (source["file_sha256"]!=hashes[RECORDS[f"fine_straight_{width}"]+".json"] or
                   source["qualified"]!=straight["qualified"]):
                raise ValueError("A device has lost its actual measured straight-guide reference.")
        for direction in interference["third_channel"]:
            match=direction["matched_r32"]
            if "EME_t" not in match:
                continue
            width=direction["input_width_nm"]
            src=next(r for r in junction if r["width_nm"]==width and r["half_length_um"]==1.25)
            t=complex(*direction["Meep_t"])
            phase=cmath.phase(t*complex(*match["EME_t"]).conjugate())
            if (not math.isclose(phase,match["signed_phase_difference_rad"],abs_tol=1e-12) or
                match["qualified"]!=all(match["criteria"].values()) or
                match["qualified"] and not src["continuity_pass"]):
                raise ValueError("The refined step decision disagrees with the signed field phase or junction continuity.")
            scattering.append(dict(input_width_nm=width,meep_T=power(direction["Meep_t_flux_calibrated"]),
                    eme_T=power(match["EME_t"]),meep_R=power(direction["Meep_r"]),eme_R=power(match["EME_r"]),
                    reflection_floor=direction["reflection_floor"],signed_phase_difference_rad=phase,
                    qualified=match["qualified"],criteria=match["criteria"]))
    return dict(straights=straights,junction=junction,scattering=scattering,lower_bounds=junction_bound_rows(records,hashes),reciprocity=reciprocity_rows(records,hashes),sector_radiation=sector_radiation_rows(records,hashes)+sector_radiation_rows(records,hashes,wide=True))


def weak_port_rows(records):
    if "recovery" not in records or "weak_tidy" not in records:
        return []
    recovered={r["window_um"]:r for r in records["recovery"]["cases"]}
    rows=[]
    for independent in records["weak_tidy"]["cases"]:
        span,width=independent["transverse_window_um"],independent["nominal_width_um"]
        study=recovered[span]
        port=next(r for r in study["ports"] if r["side"]=={.5:0,.46:1}[width] and r["ordinal"]==3)
        if (study["arrays_sha256"]!=independent["sources"]["native_array_sha256"]
                or study["metadata_sha256"]!=independent["sources"]["native_metadata_sha256"]
                or port["neff"]!=independent["native_n"]):
            raise ValueError("The independent near-cutoff field does not refer to the acquired native physical mode.")
        chosen=independent["selected_candidate"]
        rows.append(dict(window_um=span,width_um=width,native_n=port["neff"],tidy_n=independent["tidy_n"][chosen],
                   EH_overlap=independent["field_overlaps"][chosen],margin=independent["identity_margin"],
                   native_continuity=port["continuity"],relative_index_error=independent["relative_real_index_error"],
                   absorber_fraction=port["pml_intensity_fraction"],field_identified=all(independent["gates"].values()),
                   scattering_phase_status="Withheld" if not port["gates"]["continuity"] else "Independent scattering reference required"))
    if len(rows)!=4 or len({(r["window_um"],r["width_um"]) for r in rows})!=4:
        raise ValueError("One weak-port validation case was duplicated or missing.")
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
        tidy=tidy_rows(measurements),weak_modes=weak_port_rows(measurements),radiation=radiation_rows(measurements), single_target_gates=measurements["tidy"]["gates"],
        single_target_mesh=measurements["tidy"]["tidy_40_to_80"], single_target_window=measurements["tidy"]["tidy_3_to_5_um"],
        tracked_mesh=measurements.get("track", {}).get("external_mesh"),
        pending_full_domain_modes=measurements.get("track", {}).get("pending", []),
        shared_tensor_mesh=measurements.get("tensor", {}).get("mesh"),
        shared_tensor_fine=measurements.get("fine", {}).get("changes"),
        default_mesh_steps=measurements.get("default", {}).get("changes"),
        parity_invariance=measurements.get("parity", {}).get("neutral_symmetry_control"),
        missing=[name+".json" for key,name in RECORDS.items() if key not in measurements],
        excluded_port=measurements["matched"]["excluded_port"])


def source_hashes(raw):
    return {key: hashlib.sha256(value).hexdigest() for key,value in raw.items()}


def verified_summary(raw, measurements):
    hashes = source_hashes(raw)
    # The aggregate open-boundary record omits the registration digest.
    # All eight open-pml acquisition receipts carry this same protocol.
    if "open" in measurements and hashes[RECORDS["p_open"]+".json"] != (
            "645397503755d39bb763cb16527b1d3eed2745ff3b7f5ce4f58ca7fc9258f3db"):
        raise ValueError("The open-boundary protocol differs from the eight Meep acquisitions.")
    cases = measurements["tidy"]["cases"]
    if len(cases) != 4 or any(len(case["measurements"]) != 2 or any(
            item["config"].get("protocol_sha256") != hashes[RECORDS["p_tidy"]+".json"]
            for item in case["measurements"]) for case in cases):
        raise ValueError("The single-target protocol differs from the Tidy3D mode measurements.")
    protocol_hash = hashes[RECORDS["p0"]+".json"]
    if any(measurements[k]["protocol_sha256"] != protocol_hash for k in ("original","matched")):
        raise ValueError("The recorded periodic acquisition protocol differs from the supplied protocol.")
    if "track" in measurements and measurements["track"]["protocol_sha256"] != hashes[RECORDS["p_track"]+".json"]:
        raise ValueError("The saved tracking measurements reference a different protocol.")
    if "tensor" in measurements and measurements["tensor"]["protocol_sha256"] != hashes[RECORDS["p_tensor"]+".json"]:
        raise ValueError("The shared-tensor comparison references a different protocol.")
    for child, parent, protocol in (("fine","tensor","p_fine"),("parity","track","p_parity"),("default","tidy","p_default")):
        if child in measurements:
            digest = measurements[child].get("coarse_source_sha256", measurements[child].get("full_domain_sha256"))
            if digest != hashes[RECORDS[parent]+".json"] or measurements[child]["protocol_sha256"] != hashes[RECORDS[protocol]+".json"]:
                raise ValueError("The refinement source measurements or registered controls changed.")
    if "default" in measurements and measurements["default"]["native_fine_sha256"]!=hashes[RECORDS["fine"]+".json"]:
        raise ValueError("The binary guide audit lost its original fine native basis.")
    for study,protocol in (("weak_window","p_weak_window"),("recovery","p_recovery"),("weak_tidy","p_weak_tidy"),("radiation","p_radiation")):
        if study in measurements and measurements[study]["protocol_sha256"]!=hashes[RECORDS[protocol]+".json"]:
            raise ValueError("The open-port physics or registration changed.")
    if "recovery" in measurements and measurements["recovery"]["original_sha256"]!=hashes[RECORDS["weak_window"]+".json"]:
        raise ValueError("The original unrecovered boundary poles do not match the retained reconstruction.")
    if "radiation" in measurements and measurements["radiation"]["independent_tidy_reference_sha256"]!=hashes[RECORDS["weak_tidy"]+".json"]:
        raise ValueError("The radiation basis study references a different independently measured third mode.")
    value = summarize(measurements)
    value["cluster_modes"]=cluster_rows(measurements,hashes)
    value["third_launch"]=third_launch_rows(measurements,hashes)
    value["source_mesh"]=source_mesh_rows(measurements,hashes)
    value["refined_weak"]=refined_weak_rows(measurements,hashes)
    value["source_sha256"] = hashes
    return value


def bundle(raw, measurements):
    summary = verified_summary(raw, measurements)
    notebook = {"nbformat":4, "nbformat_minor":5,
        "metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},
        "cells":[{"id":"guide","cell_type":"markdown","metadata":{},"source":[
            "# Finite-height waveguide measurements\n",
            "Extract the archive, then run this notebook from its folder. It checks source hashes and reconstructs the measured quantities using Python's standard library. Loss values in the modal table require identification of both the lossless and absorbing fields. The report retains the raw signed candidate indices and attenuation diagnostics for every solve.\n"]},
            {"id":"review","cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":[
            "from pathlib import Path\n","from inspect_evidence import verify_archive\n",
            "report = verify_archive(Path.cwd())\n",
            "[(row['pol'], row['mesh'], row['widths_nm'], row['mpb_R'], row['eme_R']) for row in report['periodic'] if row['geometry'] == 'Matched material']"]},
            {"id":"modes","cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":[
            "[(row['method'], row['mesh'], row['neff'], row['mode_assigned_alpha_per_um'], row['identity'], row['field_status']) for row in report['tidy']]"]},
            {"id":"cluster","cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":["report['cluster_modes']"]},
            {"id":"cutoff","cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":[
                "[(r['width_um'], r['window_um'], r['native_n'], r['tidy_n'], r['EH_overlap'], r['scattering_phase_status']) for r in report['weak_modes']]"]},
            {"id":"radiation","cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":[
                "[(r['window_um'],r['auxiliary'],r['third_left'],r['third_right'],r['status']) for r in report['radiation']]"]},
            {"id":"launch","cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":[
                "[(r['width_nm'],r['real_n'],r['overlap'],r['admitted'],r['straight_purity'],r['straight_through']) for r in report['third_launch']]"]},
            {"id":"fine-step","cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":[
                "report['refined_weak']"]},
            {"id":"source-mesh","cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":[
                "[(r['width_nm'],r['mesh'],r['aperture_um'],r['light_line_surplus'],r['admitted']) for r in report['source_mesh']]"]}]}
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in raw.items():
            archive.writestr("measurements/"+name, data)
        files={n:(PORTABLE_ROOT/n).read_bytes() for n in PORTABLE_FILES}
        hashes={n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
        if hashes!=PORTABLE_HASHES:
            raise ValueError("An original portable waveguide project or numerical source changed.")
        for name,contents in files.items():
            archive.writestr("weak-guided-port/"+name,contents)
        archive.writestr("weak-guided-port/manifest.json",json.dumps(hashes,sort_keys=True))
        archive.writestr("inspect_evidence.py", REVIEWER_SOURCE)
        archive.writestr("inspect.ipynb", json.dumps(notebook, indent=2))
        archive.writestr("summary.json", json.dumps(summary, sort_keys=True, indent=2, allow_nan=False))
        archive.writestr("README.txt", "Run python inspect_evidence.py after extracting the archive, or open inspect.ipynb.\n"
            "The measurements directory contains solver-derived reports and preregistered controls. The script verifies their SHA-256 hashes and reconstructs the stored comparison.\n"
            "Both editable Studio projects and their checksum-bound Python and Jupyter replay are enclosed. "
            "To inspect them, run python weak-guided-port/replay.py. The ports stage reruns the two original six-port guides. "
            "The sources stage adds independent Meep/MPB launch solves; straight also runs a fresh 500 nm three-dimensional guide. "
            "Choose your local solver with --solver-python and an empty --output directory. Exact native versions are recorded in numerical-sources.json.gz. "
            "Other independent benchmark acquisitions are available in the IsoPhotonIX research source.\n")
    return output.getvalue()


def verify_archive(folder):
    recorded = json.loads((folder/"summary.json").read_bytes())
    raw, measurements = read_records(folder/"measurements")
    review = verified_summary(raw, measurements)
    if review != recorded:
        raise ValueError("Saved output or measured source bytes differ from the recorded review.")
    physical=folder/"weak-guided-port"
    if not (physical/"manifest.json").is_file():
        raise ValueError("The original editable waveguide projects and acquisition source are missing.")
    manifest=json.loads((physical/"manifest.json").read_bytes())
    if manifest!=PORTABLE_HASHES:
        raise ValueError("Unexpected portable waveguide study or solver source.")
    if any(hashlib.sha256((physical/name).read_bytes()).hexdigest()!=manifest[name] for name in PORTABLE_FILES):
        raise ValueError("An exported physical waveguide project, notebook or measured numerical source changed.")
    return review


if __name__ == "__main__":
    print(json.dumps(verify_archive(Path(__file__).resolve().parent), indent=2, allow_nan=False))
