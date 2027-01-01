"""Refine only the other 418 intervals and predict the withheld complex reflection."""
import json
from pathlib import Path

import numpy as np
from scripts import metric_axial30 as base, metric_axial35 as control
from scripts.metric_native_checkpoint import sha

STUDY = "taper-far01"
PROTOCOL = base.PROTOCOL.with_name("taper-far01.md")
FORECAST = PROTOCOL.with_name("taper-far01.json")
DT, CONFIG_FS, END_FS = base.DT, base.CONFIG_FS, base.END_FS
extend, courant, FixedHorizon = base.extend, base.courant, base.FixedHorizon
CUTS = (1080,1200,1320)


def vertical(z,study):
    if study != STUDY:
        raise ValueError("Unregistered far-end taper")
    return base.vertical(z,base.STUDY)


def refine(x):
    i,j = (int(np.argmin(abs(x-v))) for v in (-49.,-13.))
    if (i<1 or j+1>=len(x) or j-i!=900 or not np.allclose(np.diff(x[i-1:j+2]),.04,rtol=.001,atol=0)):
        raise ValueError("Expected unchanged taper pitch and endpoints")
    seam = i+482
    s = np.linspace(x[seam],x[j],16385)
    h = np.maximum(.030,x[seam+1]-x[seam]-.12*np.minimum(s-s[0],s[-1]-s))
    u = np.r_[0.,np.cumsum(.5*np.diff(s)*(1/h[:-1]+1/h[1:]))]
    finer = np.interp(np.linspace(0.,u[-1],int(np.ceil(u[-1]))+1),u,s)
    result = np.r_[x[:seam],finer,x[j+1:]]
    widths = np.diff(np.r_[x[seam-1],finer,x[j+1]])
    if not (.0299<min(widths)<=.030 and max(widths)<.0401 and max(abs(np.diff(np.log(widths))))<=np.log(1.15)):
        raise ValueError("Unregistered pitch or join")
    np.testing.assert_array_equal(result[:seam+1],x[:seam+1])
    np.testing.assert_array_equal(result[-(len(x)-j):],x[j:])
    return result


def taper_grid(x):
    return refine(base.parent.taper_grid(x))


def check_native(root,meta,coords,host=False):
    from scripts.check_metric_etch import MATCH, read
    role = meta["role"]
    p = base.control(root,role)
    old = read(p)
    if host:
        old["source_delay_sha256"] = read(root/"collection/preflight.json")["stage"][role]["metadata"]["source_delay_sha256"]
    if (meta["physical_study"],meta["protocol_sha256"],meta["dt_seconds"]) != (STUDY,sha(PROTOCOL),DT):
        raise ValueError("Wrong far-end acquisition")
    for k in (*MATCH,"courant_factor","grid_implementation_sha256","observation_implementation_sha256"):
        if meta[k] != old[k]:
            raise ValueError("Changed "+k)
    with np.load(p.with_suffix(".npz"),allow_pickle=False) as a:
        x = refine(a["edges_x_um"])
        n = len(x)-len(a["edges_x_um"])
        np.testing.assert_array_equal(coords["edges_x_um"],x)
        for k in ("edges_y_um","edges_z_um","upper_x_edges_um","upper_y_edges_um",
                  "port_y_edges_um","port_z_edges_um","wavelength_um"):
            np.testing.assert_array_equal(coords[k],a[k])
    slices = old["verified_native_slices"]
    for k in ("upper","beam"):
        slices[k][0] = [v+n for v in slices[k][0]]
    shape = old["half_y_shape"]
    shape[0] += n
    if list(meta["half_y_shape"])!=shape or json.loads(json.dumps(meta["verified_native_slices"]))!=slices:
        raise ValueError("Changed source or signed receiver")
    return p


def factorial(early,final,z):
    """Independent solution of local effects after removing the inferred late component."""
    c,n,b,f = (np.asarray(z[k]) for k in "cnbf")
    rc,rn,rb = (np.asarray(final[k]) for k in "cnb")
    ec,en,eb = (np.asarray(early[k]) for k in "cnb")
    delay = rc-ec
    plain = rc+rb-rn
    forecast = plain+delay*(f+n-c-b)
    design = np.array([[1,0,0],[1,1,0],[1,1,1]])
    local = np.linalg.solve(design,np.stack([rc-delay*c,rn-delay*n,rb-delay*b]))
    np.testing.assert_allclose(local[0]+local[2]+delay*f,forecast,atol=1e-13,rtol=0)
    return ec+eb-en,plain,forecast


def former(root):
    from scripts.cross_taper_returns import controls
    from scripts import check_metric_echo as echo
    plan = json.loads(echo.PLAN.read_bytes())
    a = echo.read(echo.DOC/"finite-fiber-axial30.json.gz",plan["axial"])
    c = echo.read(echo.DOC/"finite-fiber-collection.json.gz",plan["control"])
    _,phases,u,n = controls()
    t = np.asarray(a["window_fs"])
    series = {}
    for k,report,folder,item in (
            ("c",c,"collection/upper-wide",a["original"]),
            ("n",n,"split/taper-split",n["split"]),
            ("b",a,"axial30/taper-inner-30nm",a["refined"])):
        row = echo.read(root/folder/"spectrum.json",report["spectrum" if k=="n" else "spectrum_sha256"])
        if row["wavelength_um"]!=a["wavelength_um"]:
            raise ValueError("Changed wavelengths")
        series[k] = np.array(echo.histories(row,report["anchor"],item,t.tolist()))
    return a,u,n,phases,series,t


def column(v):
    return dict(real=v.real.tolist(),imag=v.imag.tolist())


def predict(root):
    from scripts import measure_metric_taper_dispersion as model
    a,u,n,phases,series,t = former(root)
    xz = base.control(root,"device").with_suffix(".npz")
    with np.load(xz,allow_pickle=False) as arr:
        x,z = arr["edges_x_um"],arr["edges_z_um"]
    tap = model.settings("tidy3d",12)
    before,after = np.array([[model.model_phase(grid,z,DT*1e15,tap,w)["phase_rad"]
               for w in [1500,1525,1550,1575,1600]] for grid in (x,refine(x))])
    phases["far"] = (after-before).tolist()
    q = {k:np.exp(2j*np.asarray(phases[label])) for k,label in zip("cnbf",("40","split","30","far"))}
    final = {k:s[:,-1] for k,s in series.items()}
    law = control.forecast(final["c"],final["b"],phases["30"],phases["far"])
    models = {k:v for k,v in law.items() if k!="pitch_squared"}
    models["unchanged_near"] = column(final["n"])
    prompt = {}
    for cut in CUTS:
        j, = np.flatnonzero(abs(t-cut)<=.0360001)
        first,plain,ret = factorial({k:s[:,j] for k,s in series.items()},final,q)
        models["additive"] = column(plain)
        models[f"late_{cut}"] = column(ret)
        prompt[str(cut)] = column(first)
    return dict(plan=sha(PROTOCOL),worker=sha(Path(__file__)),model=sha(Path(model.__file__)),
                endpoints=[a["spectrum_sha256"],u["spectrum"],n["spectrum"]],
                phase={k:np.asarray(v).tolist() for k,v in phases.items()},models=models,early=prompt)


if __name__=="__main__":
    import sys
    result = predict(Path(sys.argv[1]).resolve())
    payload = json.dumps(result,indent=2,allow_nan=False)
    with Path(sys.argv[2]).open("x") as stream:
        stream.write(payload+"\n")
    print(result["phase"]["far"])
