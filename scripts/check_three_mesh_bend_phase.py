"""Separate the isolated curved propagation correction from the measured straight pulse phase."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_ring_filed_mode import FSP_SHA, area_operator, verified
from scripts.compare_ring_reference_dispersion import RECEIPTS, inputs
from scripts.loaded_ring_x_registration import ROOT, digest, key, read
from scripts.loaded_ring_x_spectra import WAVES
from scripts.ring_vertical_registration import case


def native_error(data, mesh, radius):
    receipt, stage = read(data, key(mesh, "bottom-reference"))
    with np.load(stage) as raw:
        eps = raw["permittivity_cross_section"][[1,2,0]]
    _, ny, nz = eps.shape
    y = (np.arange(ny+1)-ny/2)/mesh + 7.2
    z = (np.arange(nz+1)-nz/2)/mesh + .09
    a, b = [np.argmin(abs(y-3.6-v)) for v in (-radius, radius)]
    c, d = [np.argmin(abs(z-.09-v)) for v in (-radius, radius)]
    position = receipt["config"]["geometry"]["vertical_center_shift_cells"] / mesh
    cross = area_operator((y[a:b], z[c:d]-position, y[a:b+1]-.5/mesh, z[c:d+1]-.5/mesh-position), 3.48, 1.44)
    return float(np.max(abs(np.array(cross)-eps[:,a:b,c:d])))


def run(paths, project):
    folder = ROOT / "docs/verification"
    prior = folder / "ring-vertical-registration.json"
    historical = json.loads(prior.read_bytes())["cases"]
    wave = json.loads((folder / "ring-filed-mode.json").read_bytes())["wave_um"]
    gauge = verified(project, FSP_SHA)
    section = {}
    measurements = {}
    for mesh, data in zip(RECEIPTS, paths):
        measurements[mesh] = inputs(data, mesh)
        for radius in (1.45,1.65):
            name = f"r{mesh}_crop{radius}"
            if mesh == 28:
                row = case(data, gauge, mesh, wave, .5, radius)
            else:
                row = historical[name]["filed_registration"]
            error = native_error(data, mesh, radius)
            modes = row["curved"]
            correction = {sign: 2*np.pi/wave*(op["mode"]["neff"]-row["straight"]["continuous"])
                          for sign,op in modes.items()}
            section[name] = dict(correction_per_um=correction, cropped_native_eps_max_error=error,
                modes=modes, straight=row["straight"], qualified=bool(error<=2e-5 and all(v["tracked"] for v in modes.values())))
    pairs = {}
    for old, new in ((20,24),(24,28),(20,28)):
        old_ports, older, _ = measurements[old]
        new_ports, newer, _ = measurements[new]
        start = older[1]["wavelength_um"]
        end = newer[1]["wavelength_um"]
        samples = []
        for radius in (1.45,1.65):
            for sign in ("-1","1"):
                change = (section[f"r{new}_crop{radius}"]["correction_per_um"][sign]
                          - section[f"r{old}_crop{radius}"]["correction_per_um"][sign])
                for bus in old_ports:
                    a, b = old_ports[bus],new_ports[bus]
                    valid = a["valid"] & b["valid"] & (abs(WAVES-start)<=.015)
                    wave_axis = WAVES[valid]
                    for i, (before,after) in enumerate(zip(a["beta"][:,valid],b["beta"][:,valid])):
                        beta = np.interp(start,wave_axis,before)-change
                        if not np.all(np.diff(after)<0) or not after[-1]<beta<after[0]:
                            raise ValueError("Isolated-bend prediction falls outside monotonic measured reference propagation.")
                        estimate = np.interp(beta, after[::-1], wave_axis[::-1])
                        samples.append(dict(crop_um=radius, sign=sign, bus=bus, window=i, delta_beta_per_um=change,
                                            predicted_nm=1000*estimate, predicted_shift_nm=1000*(estimate-start),
                                            actual_minus_prediction_nm=1000*(end-estimate)))
        spread = max(abs(a["predicted_nm"]-b["predicted_nm"]) for a in samples for b in samples
                     if a["bus"]==b["bus"] and a["sign"]==b["sign"] and a["window"]==b["window"] and a["crop_um"]!=b["crop_um"])
        pairs[f"r{old}_to_r{new}"] = dict(measured_nm=end*1000, measured_shift_nm=1000*(end-start),
             samples=samples, maximum_matched_crop_spread_nm=spread,
             all_predictions_within_tolerance=bool(max(abs(v["actual_minus_prediction_nm"]) for v in samples)<=.30))
    return dict(protocol_sha256=digest(folder/"ring-three-mesh-bend-protocol.json"),historical_control_sha256=digest(prior),
                source_sha256=digest(Path(__file__)), filed_mode_sha256=FSP_SHA, filed_mode_wavelength_um=wave,
                native_straight_inputs={k:v[2] for k,v in measurements.items()},sections=section,pairs=pairs,
                all_section_identities=all(s["qualified"] for s in section.values()),
                physical_model_pass=bool(all(s["qualified"] for s in section.values()) and
                    all(x["maximum_matched_crop_spread_nm"]<=.30 and x["all_predictions_within_tolerance"] for x in pairs.values())),
                scope="Local cylindrical bends on both radial orientations. The Cartesian curved-wall stencil, bus approach, and complete loaded line shape require separate controls.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("r20","r24","r28","project","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run((a.r20,a.r24,a.r28),a.project),indent=2,allow_nan=False)+"\n")
