"""Decompose the held-out return errors on pinned signed histories."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import check_metric_echo as echo
from scripts.cross_taper_returns import controls

PLAN = echo.DOC/"taper-window01.md"


def predict(a,b,z):
    """Two-point affine prediction and independent direct system."""
    if np.min(abs(z["30"]-z["40"])) < .5:
        raise ValueError("Ill-conditioned calibration pair")
    q = (z["trial"]-z["40"])/(z["30"]-z["40"])
    predicted = a+(b-a)*q
    for i in range(len(a)):
        u,v = np.linalg.solve([[1,z["40"][i]],[1,z["30"][i]]],[a[i],b[i]])
        np.testing.assert_allclose(predicted[i],u+v*z["trial"][i],atol=1e-13,rtol=0)
    return predicted


def parts(series, z, cut):
    stop = {k:v[:,-1] for k,v in series.items()}
    early = {k:v[:,cut] for k,v in series.items()}
    late = {k:stop[k]-early[k] for k in early}
    def forecast(d):
        return predict(d["40"],d["30"],z)
    total = stop["trial"]-forecast(stop)
    first = early["trial"]-forecast(early)
    pred = forecast(late)
    actual = late["trial"]
    last = actual-pred
    np.testing.assert_allclose(first+last,total,atol=1e-12,rtol=0)
    if min(abs(pred)) <= 1e-14 or min(abs(total)) <= 1e-14:
        raise ValueError("Unresolved orientation")
    along = actual*(pred.conj()/abs(pred))
    ray = abs(along-np.maximum(along.real,0))
    circle = abs(abs(actual)-abs(pred))
    def pair(v):
        return np.column_stack((v.real,v.imag)).tolist()
    return dict(first=pair(first),last=pair(last),total=pair(total),
                fraction_late=(last/total).real.tolist(),late_predicted=pair(pred),
                radial_tangential=pair(along-abs(pred)),amplitude_only_error=ray.tolist(),
                phase_only_error=circle.tolist(),amplitude_only_pass=(ray<=.005).tolist(),
                phase_only_pass=(circle<=.005).tolist())


def evaluate(root):
    if echo.digest(PLAN)!="91b2a203363257b0a8e4d20fd83712ff4f99b451d709bc89ecfb6b722a2760c6":
        raise ValueError("Changed window protocol")
    returns, phases, u, s = controls()
    plan = json.loads(echo.PLAN.read_bytes())
    a = echo.read(echo.DOC/"finite-fiber-axial30.json.gz",plan["axial"])
    c = echo.read(echo.DOC/"finite-fiber-collection.json.gz",plan["control"])
    t = np.array(a["window_fs"])
    histories,guide,source = {},{},{}
    for name,folder,report,endpoint in (
        ("40","collection/upper-wide",c,a["original"]),
        ("30","axial30/taper-inner-30nm",a,a["refined"]),
        ("35","axial35/taper-inner-35nm",u,u["held_out"]),
        ("split","split/taper-split",s,s["split"])):
        source[name] = report["spectrum_sha256" if name in ("40","30") else "spectrum"]
        raw = echo.read(root/folder/"spectrum.json",source[name])
        if raw["wavelength_um"] != a["wavelength_um"]:
            raise ValueError("Different wavelengths")
        traces = echo.histories(raw,report["anchor"],endpoint,a["window_fs"])
        h = histories[name] = np.asarray(traces)
        if h.shape != (5,19) or not np.isfinite(h).all():
            raise ValueError("Incomplete signed history")
        np.testing.assert_allclose(h[:,-1],returns[name],atol=1e-12,rtol=0)
        guide[name] = np.array(echo.components(endpoint["spectrum"]["s21"]))
    result = {}
    for case,report in (("35",u),("split",s)):
        series = {k:histories[case if k=="trial" else k] for k in ("40","30","trial")}
        unit = {k:np.exp(2j*np.array(phases[case if k=="trial" else k])) for k in series}
        ratio = {k:guide[case if k=="trial" else k]/guide["40"] for k in series}
        variants = {}
        for name,z in (("phase",unit),("magnitude",{k:unit[k]*abs(ratio[k])**2 for k in series}),
                       ("complex",{k:ratio[k]**2 for k in series})):
            residual = series["trial"][:,-1]-predict(series["40"][:,-1],series["30"][:,-1],z)
            if name=="phase":
                np.testing.assert_allclose(abs(residual),report["reflection"]["methods"]["two_pass"]["error"],
                                           rtol=0,atol=1e-12)
            variants[name] = dict(error=abs(residual).tolist(),passed=(abs(residual)<=.005).tolist())
        windows = []
        for time in (1080,1200,1320):
            k, = np.flatnonzero(abs(t-time)<=.0360001)
            windows.append(dict(time_fs=t[k],**parts(series,unit,k)))
        result[case] = dict(variants=variants,windows=windows)
    return dict(plan=echo.digest(PLAN),code=echo.digest(Path(__file__)),sources=source,cases=result,
                late_1525=all(v["fraction_late"][1]>=.8 for v in result["split"]["windows"]))


if __name__=="__main__":
    data = evaluate(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("xb") as f:
        f.write(gzip.compress(json.dumps(data,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    for k,record in data["cases"].items():
        print(k,[(method,sum(v["passed"]),v["error"][1]) for method,v in record["variants"].items()])
        for v in record["windows"]:
            print(v["time_fs"],*[v[n][1] for n in ("fraction_late","amplitude_only_error","phase_only_error")])
