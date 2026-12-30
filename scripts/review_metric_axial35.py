"""Test frozen reflected fields on the withheld taper without transforming the measurements."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import metric_axial35 as trial, review_metric_axial30 as check
from scripts import check_metric_echo as echo, run_metric_axial35 as worker
from scripts.metric_native_checkpoint import sha

HOST = "30b98a73f54a83c8b909470a58e591826ad963e32643f9f816f30560d6011609"


def verify_plan(root):
    worker.overlay(root)
    path = root/"axial35/preflight.json"
    host = check.read(path)
    if sha(path) != HOST or host["sources"] != worker.inputs(root):
        raise ValueError("Different preflight, worker or forecast")
    return host


def discriminate(value, forecast, first, second):
    enabled = np.logical_and(*[item["direct"]["weak_return"]["amplitude_available"]
                                for item in (first, second)])
    measured = echo.components(value["spectrum"]["s11"])
    result = trial.grade(measured, forecast["predictions"], enabled)
    methods = result["methods"]
    best = methods["two_pass"]["rms"]
    pred = {name:np.array(echo.components(d)) for name,d in forecast["predictions"].items()}
    for name, p in pred.items():
        residual = np.asarray(measured)-p
        rms = np.sqrt(np.mean(residual.real**2+residual.imag**2))
        np.testing.assert_allclose(rms,methods[name]["rms"],atol=1e-14,rtol=0)
        if name == "two_pass":
            continue
        methods[name]["rms_minus_two_pass"] = methods[name]["rms"]-best
        methods[name]["forecast_separation_rms"] = float(np.sqrt(np.mean(abs(p-pred["two_pass"])**2)))
    # The sum of both absolute errors cannot fall below endpoint separation.
    a,b = (np.array(v["direct"]["complex_return_delta_magnitude"]) for v in (first, second))
    c = abs(pred["unchanged_40"]-pred["unchanged_30"])
    if (a+b+2.e-11 < c).any():
        raise ValueError("Conflicting complex return comparisons")
    np.testing.assert_allclose(a,methods["unchanged_40"]["error"],atol=1e-11,rtol=0)
    np.testing.assert_allclose(b,methods["unchanged_30"]["error"],atol=1e-11,rtol=0)
    result["minimum_worse_adjacent_return"] = (c/2).tolist()
    return result


def review(root):
    host = verify_plan(root)
    forecast = check.read(trial.FORECAST)
    previous = echo.read(trial.PROTOCOL.with_name("finite-fiber-axial30.json.gz"),forecast["endpoints"])
    report, original, basis, coarse, delta, edges = check.controls(root)
    folder = root/"axial35"/trial.STUDY
    stored = check.read(folder/"spectrum.json")
    prior = check.prior
    if (prior.reduce(folder/"native",20) != stored or stored["receiver_sha256"] != check.array_sha(basis)
            or stored["commercial_reference_sha256"] != report["vendor_sha256"]
            or stored["wavelength_um"] != report["wavelength_um"]
            or stored["vendor_guide_power"] != report["vendor_power"]):
        raise ValueError("Different spectra, projection or reference")
    pair = check.native_pair(folder/"native","tidy3d",20,"gpu","run","mirror-y")
    clocks,ids = {},set()
    for role, (m,f) in pair.items():
        np.testing.assert_array_equal(f["upper_y_edges_um"],edges)
        pre = host["stages"][role]
        if (sha(trial.check_native(root,m,f)) != pre["control"] or m != stored["native"][role]
                or any(m[k]!=pre["metadata"][k] for k in ("epsilon_sha256", "worker_sha256",
                       "study_implementation_sha256", "study_dispatch_sha256", "protocol_sha256"))):
            raise ValueError("The native acquisition differs from its host preflight")
        clock = check.clock(folder,role,m,horizons=trial.END_FS,protocol=trial.PROTOCOL)
        if not clock["acquisition_id"] or clock["acquisition_id"] in ids:
            raise ValueError("Repeated native acquisition")
        ids.add(clock["acquisition_id"])
        clock["windows"] = [[w["start"],w["end"],w["sha256"],w["performance"]["acquisition_id"]]
                            for w in m["performance"]["measured_windows"]]
        clocks[role] = clock
        prior.check_duration(pair,basis,role,len(m["window_fs"]),m["duration"])
    anchor = prior.old_aperture_gauge(pair,delta)
    endpoint = prior.epoch(pair,basis,anchor,check.settle(pair,basis),coarse)
    ratio = check.gauge(stored)/check.gauge({"common_physical_planes":anchor})
    for k,power in (("s11",2),("s21",1)):
        np.testing.assert_allclose(prior.crop.complex_history(endpoint["spectrum"][k]),
            prior.crop.complex_history(stored["spectrum"][k])*ratio**power,atol=1.e-11,rtol=0)
        np.testing.assert_allclose(prior.crop.complex_history(original["spectrum"][k]),
            prior.crop.complex_history(previous["original"]["spectrum"][k]),atol=1.e-11,rtol=0)
    vendor = report["vendor_power"]
    first = check.compare(original,endpoint,vendor,forecast["phase35"])
    step = np.subtract(forecast["phase30"],forecast["phase35"]).tolist()
    second = check.compare(endpoint,previous["refined"],vendor,step)
    return dict(plan=sha(trial.PROTOCOL), host=HOST, code=sha(Path(__file__)), forecast=worker.FORECAST_SHA,
                controls=forecast["endpoints"], spectrum=sha(folder/"spectrum.json"), clocks=clocks,
                wavelength_um=report["wavelength_um"], anchor=anchor, held_out=endpoint,
                from40=first, to30=second, reflection=discriminate(endpoint,forecast,first,second))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    result = review(args.root.resolve())
    print(result["reflection"])
    with args.output.open("xb") as f:
        f.write(gzip.compress(json.dumps(result,allow_nan=False,separators=(",",":")).encode(),mtime=0))
