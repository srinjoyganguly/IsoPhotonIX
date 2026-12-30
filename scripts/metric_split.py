"""A predeclared spatial redistribution, preserving the leading integrated pitch error."""
import json
from pathlib import Path

import numpy as np

from scripts import metric_axial30 as base, metric_axial35 as control
from scripts.metric_native_checkpoint import sha

STUDY = "taper-split"
PROTOCOL = base.PROTOCOL.with_name("finite-fiber-split-protocol.json")
FORECAST = PROTOCOL.with_name("finite-fiber-split-forecast.json")
DT, CONFIG_FS, END_FS = base.DT, base.CONFIG_FS, base.END_FS
extend, courant, FixedHorizon = base.extend, base.courant, base.FixedHorizon


def vertical(z, study):
    if study != STUDY:
        raise ValueError("Unregistered split study")
    return base.vertical(z, base.STUDY)


def refine(x):
    """Use distance along the nominal band, without fitting any observed phases."""
    i, j = (int(np.argmin(abs(x-v))) for v in (-49., -13.))
    count = round(900 * (40**2-35**2)/(40**2-30**2))
    if (i < 1 or j+1 >= len(x) or j-i != 900 or count != 482
            or not np.allclose(np.diff(x[i-1:j+2]), .04, rtol=.001, atol=0)):
        raise ValueError("Expected the 900-cell uniform control")
    b = i+count
    s = np.linspace(x[i], x[b], 16385)
    h = np.maximum(.030, x[i+1]-x[i]-.12*np.minimum(s-s[0], s[-1]-s))
    u = np.r_[0., np.cumsum(.5*np.diff(s)*(1/h[:-1]+1/h[1:]))]
    finer = np.interp(np.linspace(0., u[-1], int(np.ceil(u[-1]))+1), u, s)
    result = np.r_[x[:i], finer, x[b+1:]]
    widths = np.diff(np.r_[x[i-1], finer, x[b+1]])
    if not (.0299 < min(widths) <= .030 and max(widths) < .0401
            and max(abs(np.diff(np.log(widths)))) <= np.log(1.15)):
        raise ValueError("Unregistered pitch or join")
    np.testing.assert_array_equal(result[:i+1], x[:i+1])
    np.testing.assert_array_equal(result[-(len(x)-b):], x[b:])
    return result


def taper_grid(x):
    return refine(base.parent.taper_grid(x))


def check_native(root, meta, coords, host=False):
    from scripts.check_metric_etch import MATCH, read
    role = meta["role"]
    p = base.control(root, role)
    prev = read(p)
    if host:
        prev["source_delay_sha256"] = read(root/"collection/preflight.json")["stage"][role]["metadata"]["source_delay_sha256"]
    if meta["physical_study"] != STUDY or meta["protocol_sha256"] != sha(PROTOCOL) or meta["dt_seconds"] != DT:
        raise ValueError("Wrong split acquisition")
    for k in (*MATCH, "courant_factor", "grid_implementation_sha256", "observation_implementation_sha256"):
        if meta[k] != prev[k]:
            raise ValueError("Changed "+k)
    with np.load(p.with_suffix(".npz")) as a:
        x = refine(a["edges_x_um"])
        n = len(x)-len(a["edges_x_um"])
        np.testing.assert_array_equal(coords["edges_x_um"], x)
        for k in ("edges_y_um", "edges_z_um", "upper_x_edges_um", "upper_y_edges_um",
                  "port_y_edges_um", "port_z_edges_um", "wavelength_um"):
            np.testing.assert_array_equal(coords[k], a[k])
    slices = prev["verified_native_slices"]
    for k in ("upper", "beam"):
        slices[k][0] = [v+n for v in slices[k][0]]
    shape = prev["half_y_shape"]
    shape[0] += n
    if list(meta["half_y_shape"]) != shape or json.loads(json.dumps(meta["verified_native_slices"])) != slices:
        raise ValueError("Changed source or signed receiver")
    return p


def predict(root):
    from scripts import measure_metric_taper_dispersion as model
    from scripts.check_metric_echo import components, read
    plan = json.loads(PROTOCOL.read_bytes())
    uniform = read(control.PROTOCOL.with_name("finite-fiber-axial35.json.gz"), plan["axial35"])
    prior = read(base.PROTOCOL.with_name("finite-fiber-axial30.json.gz"), plan["axial30"])
    frozen = read(control.FORECAST, uniform["forecast"])
    if (control.predict(root) != frozen or uniform["controls"] != plan["axial30"]
            or json.loads(base.PROTOCOL.read_bytes())["control"] != plan["control"]):
        raise ValueError("Changed baseline or 35 nm control")
    with np.load(base.control(root, "device").with_suffix(".npz")) as a:
        x, z = a["edges_x_um"], a["edges_z_um"]
    tap = model.settings("tidy3d", 12)
    before, after = np.array([[model.model_phase(h, z, DT*1e15, tap, w)["phase_rad"]
                           for w in frozen["wavelength_nm"]] for h in (x, refine(x))])
    phase = after-before
    delta = phase-np.array(frozen["phase35"])
    if not np.all(np.abs(delta) <= .05):
        raise ValueError("Grid misses the registered prediction constraint")
    pred = control.forecast(*(components(prior[k]["spectrum"]["s11"]) for k in ("original","refined")),
                            frozen["phase30"], phase)
    return dict(protocol=sha(PROTOCOL), code=sha(Path(__file__)), model=frozen["model"],
                control_forecast=uniform["forecast"], wavelength_nm=frozen["wavelength_nm"],
                phase30=frozen["phase30"], phase_split=phase.tolist(), split_minus_35=delta.tolist(),
                predictions=pred, unchanged35=uniform["held_out"]["spectrum"]["s11"])


if __name__ == "__main__":
    import sys
    record = predict(Path(sys.argv[1]).resolve())
    with Path(sys.argv[2]).open("x") as f:
        json.dump(record, f, allow_nan=False, indent=2)
        f.write("\n")
    print("Split minus 35 (rad)", record["split_minus_35"])
