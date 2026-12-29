"""Test the signed taper forecast without compensating measured phase or power."""
import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

from scripts import metric_axial30 as trial, review_metric_collection as prior
from scripts.check_metric_etch import read
from scripts.measure_finite_metric import array_sha, sha
from scripts.qualify_finite_metric import native_pair
from scripts.reduce_metric_collection import gauge
from scripts.reduce_metric_etch import clock
from scripts.review_metric_transverse import controls, settle


FORECAST = trial.PROTOCOL.with_name("finite-fiber-axial30-forecast.json")


def predictions(root):
    plan_path = root / "axial30/preflight.json"
    prediction = read(FORECAST)
    plan = read(plan_path)
    if (sha(plan_path) != prediction["preflight_sha256"]
            or plan["forecast_rad"] != prediction["forecast_rad"]
            or plan["model_sha256"] != prediction["model_sha256"]
            or plan["model_sha256"] != sha(Path(__file__).with_name("measure_metric_taper_dispersion.py"))
            or plan["preflight_sha256"] != sha(Path(__file__).with_name("run_metric_axial30.py"))):
        raise ValueError("Changed grid or prediction")
    return prediction, plan


def score(prediction, measured, eligible):
    """Circular residuals of the original, uncompensated observations."""
    errors = []
    for p, m, valid in zip(prediction, measured, eligible, strict=True):
        if not math.isfinite(p) or valid != (m is not None) or valid and not math.isfinite(m):
            raise ValueError("Invalid phase or availability")
        errors.append(math.remainder(m-p, 2*math.pi) if valid else None)
    return dict(residual_rad=errors, available=eligible,
                passed=[e is not None and abs(e)<=.10 for e in errors])


def compare(original, new, vendor, forecast):
    contrast = prior.contrast(original, new)
    contrast["budget"] = prior.collection_budget(original,new,vendor)
    for path,key in (("direct","guide_phase_delta_rad"),("common_20nm","phase_delta_rad")):
        measured = contrast[path]
        measured["prediction"] = score(forecast, measured[key], measured["phase_available"])
    return contrast


def stage(root, folder, plan, meta, raw):
    role = meta["role"]
    old = trial.check_native(root, meta, raw)
    pre = plan["stages"][role]
    if (pre["control_sha256"] != sha(old) or meta["worker_sha256"] != plan["worker_sha256"]
            or any(meta[k] != pre["metadata"][k] for k in
                   ("worker_sha256","epsilon_sha256","study_implementation_sha256","study_dispatch_sha256"))):
        raise ValueError("Changed acquisition or material sampling")
    receipt = clock(folder,role,meta,horizons=trial.END_FS,protocol=trial.PROTOCOL)
    receipt["intervals"] = [dict(start=row["start"],end=row["end"],sha256=row["sha256"],
        **{k:row["performance"][k] for k in ("acquisition_id","compile_seconds",
           "synchronized_step_seconds","cuda_event_elapsed_seconds")})
        for row in meta["performance"]["measured_windows"]]
    return receipt


def analyze(root):
    prediction, plan = predictions(root)
    report, original, basis, coarse, delta, edges = controls(root)
    folder = root / "axial30" / trial.STUDY
    stored = read(folder/"spectrum.json")
    if (prior.reduce(folder/"native",20) != stored or stored["receiver_sha256"] != array_sha(basis)
            or stored["commercial_reference_sha256"] != report["vendor_sha256"]
            or stored["wavelength_um"] != report["wavelength_um"]
            or stored["vendor_guide_power"] != report["vendor_power"]):
        raise ValueError("Different projection, recorded spectrum, receiver or reference")
    np.testing.assert_allclose(1000*np.array(stored["wavelength_um"]), prediction["wavelength_nm"], rtol=0, atol=1e-9)
    pair = native_pair(folder/"native","tidy3d",20,"gpu","run","mirror-y")
    times = {}
    for role, (meta, fields) in pair.items():
        np.testing.assert_array_equal(fields["upper_y_edges_um"],edges)
        times[role] = stage(root, folder, plan, meta, fields)
        prior.check_duration(pair,basis,role,len(meta["window_fs"]),meta["duration"])
    anchor = prior.old_aperture_gauge(pair,delta)
    settled = settle(pair,basis)
    endpoint = prior.epoch(pair,basis,anchor,settled,coarse)
    ratio = gauge(stored) / gauge({"common_physical_planes":anchor})
    for key,exponent in (("s11",2),("s21",1)):
        np.testing.assert_allclose(prior.crop.complex_history(endpoint["spectrum"][key]),
            prior.crop.complex_history(stored["spectrum"][key])*ratio**exponent, atol=1e-11,rtol=0)
    wall = read(folder/"acquisition-wall.json") if (folder/"acquisition-wall.json").exists() else None
    if wall and wall["spectrum_sha256"] != sha(folder/"spectrum.json"):
        raise ValueError("Acquisition clock mismatch")
    meta = pair["device"][0]
    return dict(protocol_sha256=sha(trial.PROTOCOL),review_sha256=sha(Path(__file__)),
        forecast_sha256=sha(FORECAST), prediction=prediction, spectrum_sha256=sha(folder/"spectrum.json"),
        timing=times, acquisition=wall, worker_sha256=meta["worker_sha256"], fdtdx=meta["fdtdx_version"],
        jax=meta["jax_version"], half_y_shape=meta["half_y_shape"], window_fs=meta["window_fs"],
        source_eh_sha256=meta["source_eh_sha256"], source_delay_sha256=meta["source_delay_sha256"],
        receiver_sha256=array_sha(basis),vendor_sha256=report["vendor_sha256"], anchor=anchor,
        wavelength_um=report["wavelength_um"],vendor_power=report["vendor_power"],
        original=original, refined=endpoint,
        axial=compare(original,endpoint,report["vendor_power"],prediction["forecast_rad"]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    data = json.dumps(analyze(args.root.resolve()),allow_nan=False,separators=(",",":")).encode()
    with args.output.open("xb") as f:
        f.write(gzip.compress(data,mtime=0))
