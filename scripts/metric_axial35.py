"""A held-out pitch test of the two-pass hypothesis for the finite taper."""
import json
from pathlib import Path

import numpy as np

from scripts import metric_axial30 as parent
from scripts.metric_native_checkpoint import sha

STUDY = "taper-inner-35nm"
PROTOCOL = parent.PROTOCOL.with_name("finite-fiber-axial35-protocol.json")
FORECAST = PROTOCOL.with_name("finite-fiber-axial35-forecast.json")
DT, CONFIG_FS, END_FS = parent.DT, parent.CONFIG_FS, parent.END_FS
extend, courant, FixedHorizon = parent.extend, parent.courant, parent.FixedHorizon


def vertical(z, study):
    if study != STUDY:
        raise ValueError("Wrong trial")
    return parent.vertical(z, parent.STUDY)


def refine(x):
    a, b = (int(np.argmin(abs(x-v))) for v in (-49., -13.))
    if b-a != 900 or not np.allclose(np.diff(x[a-1:b+2]), .04, rtol=.001, atol=0):
        raise ValueError("Expected the original 40 nm taper")
    s = np.linspace(x[a], x[b], 16385)
    density = 1 / np.maximum(.035, (x[a+1]-x[a])-.12*np.minimum(s-s[0], s[-1]-s))
    u = np.r_[0., np.cumsum(np.diff(s)*.5*(density[:-1]+density[1:]))]
    grid = np.interp(np.linspace(0, u[-1], int(np.ceil(u[-1]))+1), u, s)
    updated = np.r_[x[:a], grid, x[b+1:]]
    h = np.diff(np.r_[x[a-1], grid, x[b+1]])
    if not (.0349 < min(h) <= .035 and max(h) < .0401 and np.max(abs(np.diff(np.log(h)))) <= np.log(1.15)):
        raise ValueError("Unexpected interior or join")
    np.testing.assert_array_equal(updated[:a+1], x[:a+1])
    np.testing.assert_array_equal(updated[-(len(x)-b):], x[b:])
    return updated


def taper_grid(x):
    return refine(parent.parent.taper_grid(x))


def check_native(root, meta, coords, host=False):
    from scripts.check_metric_etch import MATCH
    role = meta["role"]
    old = parent.control(root, role)
    prior = json.loads(old.read_bytes())
    if host:
        prior["source_delay_sha256"] = json.loads((root/"collection/preflight.json").read_bytes())[
            "stage"][role]["metadata"]["source_delay_sha256"]
    if meta["physical_study"] != STUDY or meta["protocol_sha256"] != sha(PROTOCOL) or meta["dt_seconds"] != DT:
        raise ValueError("Wrong experiment")
    for key in (*MATCH, "courant_factor", "grid_implementation_sha256", "observation_implementation_sha256"):
        if meta[key] != prior[key]:
            raise ValueError("Different "+key)
    with np.load(old.with_suffix(".npz")) as prev:
        np.testing.assert_array_equal(coords["edges_x_um"], refine(prev["edges_x_um"]))
        for k in ("edges_y_um", "edges_z_um", "upper_x_edges_um", "upper_y_edges_um",
                  "port_y_edges_um", "port_z_edges_um", "wavelength_um"):
            np.testing.assert_array_equal(coords[k], prev[k])
    n = meta["half_y_shape"][0]-prior["half_y_shape"][0]
    slices = prior["verified_native_slices"]
    for k in ("upper", "beam"):
        slices[k][0] = [i+n for i in slices[k][0]]
    if n <= 0 or json.loads(json.dumps(meta["verified_native_slices"])) != slices:
        raise ValueError("Mismatched launch or receiver")
    return old


def column(v, dtype=complex):
    a = np.asarray(v, dtype=dtype)
    if a.shape != (5,) or not np.isfinite(a).all():
        raise ValueError("Five finite wavelengths required")
    return a


def forecast(r40, r30, phase30, phase35):
    r40, r30 = map(column, (r40, r30))
    end, probe = (column(p, float) for p in (phase30, phase35))
    predictions = {"unchanged_40": r40, "unchanged_30": r30,
                   "pitch_squared": r40+(35**2-40**2)/(30**2-40**2)*(r30-r40)}
    for n, name in enumerate(("one_way", "two_pass"), 1):
        p, q = np.exp(1j*n*end), np.exp(1j*n*probe)
        if min(abs(p-1)) < .5:
            raise ValueError("Poorly separated endpoints")
        value = r40+(r30-r40)*(q-1)/(p-1)
        # Solve simultaneously for the prompt and delayed coefficients, with
        # a centred phase origin and the opposite order of calibration rows.
        w = np.exp(-1j*n*probe)
        check = [sum(np.linalg.solve([[1, x*y], [1, y]], [b, a]))
                 for x, y, a, b in zip(p, w, r40, r30, strict=True)]
        np.testing.assert_allclose(check, value, rtol=1e-13, atol=1e-14)
        predictions[name] = value
    return {k: dict(real=v.real.tolist(), imag=v.imag.tolist()) for k, v in predictions.items()}


def grade(measured, predictions, eligible):
    mask = np.asarray(eligible)
    if mask.shape != (5,) or mask.dtype != bool or set(predictions) != {
            "unchanged_40", "unchanged_30", "pitch_squared", "one_way", "two_pass"}:
        raise ValueError("Incomplete comparison")
    trials = {}
    for k, v in predictions.items():
        errors = abs(column(measured)-column(v["real"], float)-1j*column(v["imag"], float))
        trials[k] = dict(error=errors.tolist(), rms=float(np.linalg.norm(errors)/np.sqrt(5)),
                         passed=(mask & (errors <= .005)).tolist())
    winner = trials["two_pass"]
    better = all(winner["rms"] < t["rms"] for k, t in trials.items() if k != "two_pass")
    return dict(methods=trials, eligible=mask.tolist(), lower_rms=better, supported=better and all(winner["passed"]))


def predict(root):
    from scripts import measure_metric_taper_dispersion as model
    from scripts.check_metric_echo import components, read
    plan = json.loads(PROTOCOL.read_bytes())
    d = read(PROTOCOL.with_name("finite-fiber-axial30.json.gz"), plan["axial30"])
    if json.loads(parent.PROTOCOL.read_bytes())["control"] != plan["control"]:
        raise ValueError("Different original mesh")
    waves = np.array(d["wavelength_um"])*1000
    np.testing.assert_allclose(waves, np.arange(1500, 1601, 25), rtol=0, atol=1e-9)
    path = parent.control(root, "device")
    with np.load(path.with_suffix(".npz")) as data:
        x, z = data["edges_x_um"], data["edges_z_um"]
    tap = model.settings("tidy3d", 12)
    p = np.array([[model.model_phase(mesh, z, DT*1e15, tap, wl)["phase_rad"] for wl in waves]
                  for mesh in (x, parent.refine(x), refine(x))])
    np.testing.assert_allclose(p[1]-p[0], d["prediction"]["forecast_rad"], rtol=0, atol=1e-10)
    result = forecast(*(components(d[k]["spectrum"]["s11"]) for k in ("original", "refined")),
                      p[1]-p[0], p[2]-p[0])
    return dict(protocol=sha(PROTOCOL), code=sha(Path(__file__)), model=sha(Path(model.__file__)),
                endpoints=plan["axial30"], grid40_control=sha(path), wavelength_nm=waves.tolist(),
                phase30=(p[1]-p[0]).tolist(), phase35=(p[2]-p[0]).tolist(), predictions=result)


if __name__ == "__main__":
    import sys
    record = predict(Path(sys.argv[1]).resolve())
    with Path(sys.argv[2]).open("x") as f:
        json.dump(record, f, allow_nan=False, indent=2)
        f.write("\n")
    print("Predicted phase change (rad)", record["phase35"])
