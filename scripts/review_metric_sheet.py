"""Test a wider physical beam against the fixed wide-domain grating.

python -m scripts.review_metric_sheet ROOT docs/verification/finite-fiber-sheet.json.gz
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import metric_sheet as trial, review_metric_transverse as wide
from scripts.check_metric_etch import read
from scripts.measure_finite_metric import array_sha, sha
from scripts.qualify_finite_metric import native_pair
from scripts.reduce_metric_collection import gauge
from scripts.reduce_metric_etch import clock

prior = wide.prior


def change(old, new, gain, vendor):
    """Separate the response to input power from the guided numerator."""
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Invalid sheet amplitude")
    budget = prior.collection_budget(old, new, vendor)
    for quantity in ("incident", "guided"):
        relative = np.asarray(budget[quantity+"_relative_change"])
        budget[quantity+"_at_equal_amplitude"] = ((1+relative)/gain**2-1).tolist()
    # Prediction concerns collected incident power only, at the first wavelength.
    budget["forecast_1500"] = budget["incident_at_equal_amplitude"][0] > 0
    return budget


def analyze(root):
    data = root/"sheet"
    folder = data/trial.STUDY
    frozen = trial.PROTOCOL.with_name("finite-fiber-transverse.json.gz")
    if sha(frozen) != read(trial.PROTOCOL)["control"]:
        raise ValueError("Unexpected wider-domain reference")
    previous = json.loads(gzip.decompress(frozen.read_bytes()))
    control, _, basis, coarse, delta, edges = wide.controls(root)
    stored = read(folder/"spectrum.json")
    if (prior.reduce(folder/"native",20) != stored or stored["receiver_sha256"] != array_sha(basis)
            or stored["commercial_reference_sha256"] != control["vendor_sha256"]
            or stored["wavelength_um"] != previous["wavelength_um"]
            or stored["vendor_guide_power"] != previous["vendor_power"]):
        raise ValueError("Changed receiver, reduction, wavelengths or vendor powers")
    np.testing.assert_allclose(1000*np.array(stored["wavelength_um"]), np.arange(1500,1601,25), atol=1e-10,rtol=0)
    plan = read(data/"preflight.json")
    pair = native_pair(folder/"native","tidy3d",20,"gpu","run","mirror-y")
    times = {}
    for role,(meta,raw) in pair.items():
        before = trial.check_native(root,meta,raw)
        pre = plan[role]
        if pre["control_sha256"]!=sha(before) or any(meta[k]!=pre["metadata"][k] for k in
            ("worker_sha256","study_implementation_sha256","study_dispatch_sha256","epsilon_sha256",
             "source_eh_sha256","sheet_gain","sheet_error","original_eh")):
            raise ValueError("Unexpected sheet, material or preflight")
        t = clock(folder,role,meta,horizons=trial.END_FS,protocol=trial.PROTOCOL)
        t["intervals"] = [dict(start=w["start"],end=w["end"],sha256=w["sha256"],
            **{k:w["performance"][k] for k in ("acquisition_id","compile_seconds",
                "synchronized_step_seconds","cuda_event_elapsed_seconds")})
            for w in meta["performance"]["measured_windows"]]
        times[role] = t
        prior.check_duration(pair,basis,role,len(meta["window_fs"]),meta["duration"])
    # Crop only for the phase anchor. Both power integrals use the entire wide plane.
    anchor = prior.old_aperture_gauge(wide.restrict(pair,edges),delta)
    for key in ("input_plane_z_um","source_x_um","source_y_um","output_plane_x_um","convention"):
        if previous["anchor"][key]!=anchor[key]:
            raise ValueError("Changed physical reference")
    end = prior.epoch(pair,basis,anchor,wide.settle(pair,basis),coarse)
    ratio = gauge(stored) / gauge({"common_physical_planes":anchor})
    for key,exponent in (("s11",2),("s21",1)):
        np.testing.assert_allclose(prior.crop.complex_history(end["spectrum"][key]),
            prior.crop.complex_history(stored["spectrum"][key])*ratio**exponent, atol=1e-11,rtol=0)
    wall = read(folder/"acquisition-wall.json") if (folder/"acquisition-wall.json").exists() else None
    if wall and wall["spectrum_sha256"]!=sha(folder/"spectrum.json"):
        raise ValueError("Timing mismatch")
    meta = pair["device"][0]
    comparison = prior.contrast(previous["wide"],end)
    comparison["budget"] = change(previous["wide"],end,meta["sheet_gain"],previous["vendor_power"])
    return dict(protocol_sha256=sha(trial.PROTOCOL),review_sha256=sha(Path(__file__)),
        preflight_sha256=sha(data/"preflight.json"),spectrum_sha256=sha(folder/"spectrum.json"),
        control=sha(frozen),timing=times,acquisition=wall,anchor=anchor,sheet=comparison,extended=end,
        receiver_sha256=array_sha(basis),vendor_sha256=control["vendor_sha256"],
        wavelength_um=previous["wavelength_um"],vendor_power=previous["vendor_power"],
        **{k:meta[k] for k in ("worker_sha256","fdtdx_version","jax_version","half_y_shape",
            "verified_native_slices","source_eh_sha256","source_delay_sha256","sheet_gain",
            "sheet_error","original_eh","original_delay")})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    raw = json.dumps(analyze(args.root.resolve()),allow_nan=False,separators=(",",":")).encode()
    if args.output.exists():
        if gzip.decompress(args.output.read_bytes())!=raw:
            raise ValueError("Existing comparison differs")
    else:
        with args.output.open("xb") as out:
            out.write(gzip.compress(raw,mtime=0))
