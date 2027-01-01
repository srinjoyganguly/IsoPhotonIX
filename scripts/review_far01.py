"""Verify the fourth taper mesh and score every signed forecast without fitting."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import metric_far01 as trial, run_metric_far01 as job
from scripts import review_metric_axial30 as check
from scripts.check_metric_echo import components, histories
from scripts.metric_native_checkpoint import sha
from scripts.review_metric_split import assess, flags

HOST = "6a632b28feded26fc075df50d043606f66ebc15806c738861e15d207bf933707"
CONTROLS = {"unchanged_40","unchanged_30","unchanged_near","one_way","two_pass","additive"}


def error(measured,predicted,available):
    expected = np.array(components(predicted))
    if (expected.shape!=(5,) or measured.shape!=(5,) or not np.isfinite(expected).all()
            or not np.isfinite(measured).all()):
        raise ValueError("Invalid signed return")
    x = measured-expected
    diff = abs(x)
    rms = np.sqrt(np.mean(x.real**2+x.imag**2))
    np.testing.assert_allclose(rms,np.linalg.norm(diff)/np.sqrt(5),atol=1e-14,rtol=0)
    return dict(error=diff.tolist(),rms=float(rms),passed=(flags(available)&(diff<=.005)).tolist(),
                residual=trial.column(x))


def grade(series,t,pred,available):
    t = np.asarray(t)
    late = {f"late_{n}" for n in trial.CUTS}
    if (series.shape!=(5,19) or t.shape!=(19,) or not np.isfinite(series).all()
            or not np.isfinite(t).all() or not np.all(np.diff(t)>0)
            or set(pred["models"])!=CONTROLS|late or set(pred["early"])!={str(n) for n in trial.CUTS}):
        raise ValueError("Incomplete registered comparison")
    rows = {k:error(series[:,-1],v,available) for k,v in pred["models"].items()}
    early = {}
    for cut in trial.CUTS:
        j, = np.flatnonzero(abs(t-cut)<=.0360001)
        early[str(cut)] = error(series[:,j],pred["early"][str(cut)],np.ones(5,bool))
    threshold = min(rows[k]["rms"] for k in CONTROLS)
    passed = bool(flags(available).all() and all(all(rows[k]["passed"]) for k in late))
    better = all(rows[k]["rms"]<threshold for k in late)
    return dict(eligible=flags(available).tolist(),models=rows,all_late_pass=passed,
                lower_rms_all=better,supported=passed and better,early=early,
                early_all_pass=all(all(row["passed"]) for row in early.values()))


def reconstruct(root, folder, host):
    report, original, basis, coarse, delta, edges = check.controls(root)
    stored = check.read(folder/"spectrum.json")
    c = check.prior
    if (stored != c.reduce(folder/"native", 20) or stored["receiver_sha256"] != check.array_sha(basis)
            or stored["commercial_reference_sha256"] != report["vendor_sha256"]
            or stored["wavelength_um"] != report["wavelength_um"] or stored["vendor_guide_power"] != report["vendor_power"]):
        raise ValueError("Different spectrum, receiver, reference or wavelengths")
    pair = check.native_pair(folder/"native", "tidy3d", 20, "gpu", "run", "mirror-y")
    clocks = {}
    for role, (m, f) in pair.items():
        np.testing.assert_array_equal(f["upper_y_edges_um"], edges)
        pre = host["stages"][role]
        if (sha(trial.check_native(root, m, f)) != pre["control"] or m != stored["native"][role]
                or any(m[k] != pre["metadata"][k] for k in ("epsilon_sha256", "worker_sha256",
                       "study_implementation_sha256", "study_dispatch_sha256", "protocol_sha256"))):
            raise ValueError("Different acquisition")
        clk = check.clock(folder, role, m, horizons=trial.END_FS, protocol=trial.PROTOCOL)
        clk["windows"] = [[w["start"], w["end"], w["sha256"], w["performance"]["acquisition_id"]]
                          for w in m["performance"]["measured_windows"]]
        clocks[role] = clk
        c.check_duration(pair, basis, role, len(m["window_fs"]), m["duration"])
    ids = {clk["acquisition_id"] for clk in clocks.values()}
    if len(ids) != 2 or not all(ids):
        raise ValueError("Missing or repeated acquisition")
    anchor = c.old_aperture_gauge(pair, delta)
    endpoint = c.epoch(pair, basis, anchor, check.settle(pair, basis), coarse)
    ratio = check.gauge(stored)/check.gauge({"common_physical_planes": anchor})
    for k, power in (("s11", 2), ("s21", 1)):
        np.testing.assert_allclose(components(endpoint["spectrum"][k]),
                                   np.asarray(components(stored["spectrum"][k]))*ratio**power, atol=1.e-11, rtol=0)
    return report, original, endpoint, anchor, clocks


def review(root):
    path = root/"far01/preflight.json"
    if sha(path)!=HOST:
        raise ValueError("Changed preflight")
    host = job.verify(root,path,job.inputs(root))
    pred = check.read(trial.FORECAST)
    folder = path.parent/trial.STUDY
    report,original,result,anchor,clocks = reconstruct(root,folder,host)
    a,u,n,_,_,t = trial.former(root)
    for k in ("s11","s21"):
        np.testing.assert_allclose(components(original["spectrum"][k]),
                                   components(a["original"]["spectrum"][k]),atol=1e-11,rtol=0)
    reference = {"40":original,"30":a["refined"],"35":u["held_out"],"split":n["split"]}
    cases,decisions,valid = {},{},np.ones(5,dtype=bool)
    for k,before in reference.items():
        forecast = np.subtract(pred["phase"]["far"],pred["phase"][k]).tolist()
        case = check.compare(before,result,report["vendor_power"],forecast)
        decisions[k] = assess(before,result,case)
        valid &= flags(case["direct"]["weak_return"]["amplitude_available"])
        cases[k] = case
    spectrum = folder/"spectrum.json"
    series = np.asarray(histories(check.read(spectrum),anchor,result,t.tolist()))
    scores = grade(series,t,pred,valid)
    for name,old in (("40","40"),("30","30"),("split","near")):
        np.testing.assert_allclose(scores["models"]["unchanged_"+old]["error"],
                   cases[name]["direct"]["complex_return_delta_magnitude"],atol=1e-11,rtol=0)
    return dict(plan=sha(trial.PROTOCOL),host=HOST,code=sha(Path(__file__)),forecast=job.FORECAST,
                spectrum=sha(spectrum),clocks=clocks,anchor=anchor,wavelength_um=report["wavelength_um"],
                far=result,from_controls=cases,decisions=decisions,reflection=scores)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    result = review(args.root.resolve())
    body = json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(body,mtime=0))
    print(result["decisions"],result["far"]["vendor"],result["reflection"]["supported"])
