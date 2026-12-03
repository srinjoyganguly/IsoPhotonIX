"""Compare the conditional axial phase of straight leads with measured commercial ring phases."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_ring_vendor_project import FSP_SHA, array, verified
from scripts.loaded_ring_x_registration import ROOT, digest, key, read
from scripts.loaded_ring_x_spectra import MODE_WAVELENGTH, WAVES, native, straight
from scripts.ring_yee_phase import axial_index


def run(data, mesh, project):
    folder = ROOT / "docs/verification"
    device = folder / ("ring-vertical-device.json" if mesh == 24 else "ring-vertical-r20-device.json")
    device_result = json.loads(device.read_bytes())
    spectral_file = data / "z-registered-spectra.npz"
    if digest(spectral_file) != device_result["dense_local_spectra_sha256"]:
        raise ValueError("Device spectra differ from the qualified run.")
    if not device_result["fixed_mode_basis_qualified"]:
        raise ValueError("The measured fields do not qualify on the filed port basis.")

    materials = folder / "ring-yee-phase.json"
    prior = json.loads(materials.read_bytes())
    filed = prior["vendor_frozen_bulk_yee_control"]
    metadata = folder / "v013-ring-project-audit.json"
    geometry = json.loads(metadata.read_bytes())
    raw = verified(project, FSP_SHA)
    if prior["sources"]["project"] != FSP_SHA or geometry["sources"]["project"]["sha256"] != FSP_SHA:
        raise ValueError("Mismatched physical project material and geometry.")
    port_x = [p["center_um"][0] for p in geometry["port_modes"]]
    xmin, xmax = min(port_x), max(port_x)
    if not np.allclose(port_x, [xmin, xmin, xmax, xmax], atol=1e-12, rtol=0):
        raise ValueError("Four symmetric physical port planes required.")
    mesh_x = array(raw, "xGrid", raw.index(b"GUIboundary\0")).real * 1e6
    dx = np.diff(mesh_x)
    weight = np.maximum(0, np.minimum(mesh_x[1:], xmax) - np.maximum(mesh_x[:-1], xmin))
    inside = weight > 1e-12
    weight, dx = weight[inside], dx[inside]
    length = xmax - xmin
    if not np.isclose(weight.sum(), length, atol=1e-11, rtol=0) or np.min(dx) <= 0:
        raise ValueError("Clipped cell widths do not cover the physical path.")

    wave = filed["wavelength_um"]
    if wave != MODE_WAVELENGTH:
        raise ValueError("The recovered mode and measured wavelength differ.")
    k = 2 * np.pi / wave
    endpoints = {}
    for dt_string, theory in filed["endpoints"].items():
        dt = float(dt_string)
        temporal_index = theory["temporal_only"] / np.sinc(k * dt / (2 * np.pi))
        check = axial_index(temporal_index, k, filed["axial_step_um"], dt)
        if abs(check - theory["full"]) > 1e-12:
            raise ValueError("Independent integrated operator does not recover the existing Yee control.")
        phase = k * sum(w * axial_index(temporal_index, k, step, dt) for w, step in zip(weight, dx, strict=True))
        endpoints[dt_string] = dict(measured_grid_integrated_phase_rad=float(phase), path_mean_phase_index=float(phase/(k*length)))

    ind = int(np.flatnonzero(WAVES == wave).item())
    lead_rows = {}
    for role in ("bottom-reference", "top-reference"):
        ref = native(data, mesh, role)
        path, fields = read(data, key(mesh, role))
        if digest(fields) != path["arrays_sha256"]:
            raise ValueError("Native two-plane signal hash differs.")
        result = straight(dict(ref, signals=ref["fixed_signals"]))
        if not result["valid"][ind]:
            raise ValueError("Two-plane phase fails the registered wavelength and window checks.")
        lead_rows[role] = dict(
            acquisition_id=path["native"]["performance"]["acquisition_id"], field_sha256=path["arrays_sha256"],
            actual_reference_x_um=path["native_port_planes_x_um"][:2],
            reconstructed_phase_index_all_windows=(result["beta"][:, ind]/k).tolist(),
        )

    bot = np.array(lead_rows["bottom-reference"]["reconstructed_phase_index_all_windows"])
    top = np.array(lead_rows["top-reference"]["reconstructed_phase_index_all_windows"])
    continuous = filed["endpoints"]["0"]["continuous"]
    with np.load(spectral_file, allow_pickle=False) as z:
        if not np.array_equal(z["wavelength_um"], WAVES):
            raise ValueError("Optical file has a different sampling axis.")
        native_s, reference_s = z["transported_s"][:, ind], z["vendor_s"][ind]
        mask = z["commercial_fixed_phase_mask"][ind]
    comparisons = {}
    for name, ch, indices in (("through", 1, bot), ("drop", 2, (bot + top)/2)):
        if not mask[ch]:
            comparisons[name] = dict(eligible=False)
            continue
        native_lead = indices * k * length
        estimates = np.array([native_lead - e["measured_grid_integrated_phase_rad"] for e in endpoints.values()])
        lower, upper = float(estimates.min()), float(estimates.max())
        measured = np.angle(native_s[:, ch] * reference_s[ch].conj())
        difference = float(max(0, lower - measured[-1], measured[-1] - upper))
        comparisons[name] = dict(eligible=True, optical_residual_rad_all_windows=measured.tolist(),
            unwrapped_lead_phase_residual_filed_continuous_rad=(native_lead-k*length*continuous).tolist(),
            conditional_filed_yee_interval_rad=[lower,upper],
            measured_within_conditional_interval=bool(lower<=measured[-1]<=upper),
            distance_from_final_observation_to_interval_rad=difference,
            observation_minus_conditional_interval_rad=[float(measured[-1]-upper),float(measured[-1]-lower)])
    return dict(mesh=mesh, wavelength_um=wave, protocol_sha256=digest(folder/"ring-axial-lead-phase-protocol.json"),
        source_sha256=digest(Path(__file__)), filed_raw_sha256=FSP_SHA, prior_operator_sha256=digest(materials),
        originating_device_receipt_sha256=digest(device), measured_device_spectra_sha256=digest(spectral_file),
        filed_axis=dict(extent_um=[xmin,xmax], traversed_cells=len(dx), minimum_pitch_nm=float(1000*dx.min()),
            maximum_pitch_nm=float(1000*dx.max()), integrated_distance_um=float(weight.sum())),
        filed_continuous_phase_index=continuous, filed_yee_time_endpoints=endpoints, native_references=lead_rows,
        observed=comparisons,
        scope="The standard Yee endpoints assume frozen bulk and a separable filed source mode along the straight path. Couplers, ring buildup, material-update dispersion and the actual code and timestep of the commercial S file can contribute independent phase. For drop, the equally split two-bus lead path excludes internal resonant circulation. No correction has been applied to either spectrum.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("mesh", type=int, choices=(20,24))
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    a.output.write_text(json.dumps(run(a.data, a.mesh, a.project), indent=2, allow_nan=False)+"\n")
