"""Check the user-facing thermal report with a dense search and an open lattice."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize_scalar

from isophotonix import thermal_ellipsometry as app
from isophotonix.materials import read_film_result
from scripts import temperature_mat01 as t, flux_si30 as f

PLAN = t.PLAN.with_name("thermal-product-mat01-yee.json")
PIN = "1d1a3cd074f94f78da9e4bdaaea2056c629e1fbbe62af14c868b4f6802df0e8b"


def independent(x, n, k, a, b, lo, hi):
    """Full interval search with direct transmitted fields and local refinement."""
    index = complex(n,k)
    def power(d):
        z = np.exp(2j*np.pi*index*d/x)
        field = 4*a*index*z/((a+index)*(index+b)+(a-index)*(index-b)*z**2)
        return abs(field)**2*b/a
    grid = np.linspace(lo,hi,2049+int(1024*(hi-lo)*n/x))
    values = power(grid)
    best = values.min()
    indices = np.flatnonzero((values[1:-1]<values[2:]) & (values[1:-1]<values[:-2]))+1
    for i in indices:
        result = minimize_scalar(power,bounds=grid[[i-1,i+1]],method="bounded",options={"xatol":1e-15})
        if not result.success:
            raise ArithmeticError(result.message)
        best = min(best,result.fun)
    return best,power


def samples():
    rng = np.random.default_rng(2756240)
    for i in range(256):
        x,n,a,b = rng.uniform([.3,1.,1.,1.],[4.,5.,2.,2.])
        k = [0.,1e-6,.003,.03,.3,1.,12.,20.][(i//4)%8]
        lo = rng.uniform(0,.5)
        width = [1e-7,.001,.3,16.][i%4]
        yield x,n,k,a,b,lo,lo+width


def tolerance(rows, measured=None):
    results = []
    for i,row in enumerate(rows):
        test = app.minimum_transmission(*row)
        if measured is not None:
            if any(measured[i][key]!=v for key,v in test.items()):
                raise ValueError("Archive or numeric implementation changed")
        v,power = independent(*row)
        lo,hi,d = test["lower"],test["upper"],test["witness_um"]
        point = power(d)
        results.append([max(lo-v,v-hi,0),hi-lo,abs(point-test["transmission"]),abs(point-v)])
        if not row[-2]<=d<=row[-1]:
            raise ArithmeticError("Witness outside interval")
    values = np.array(results)
    checks = np.all(values<=[1e-10,1e-7,1e-10,1.001e-7],axis=1)
    return dict(count=len(values),maximum=values.max(axis=0),failed=np.flatnonzero(~checks))


def discrete(wave, m, r):
    """Harmonic Yee solve with outgoing numerical air waves, then phase to both faces."""
    dt = .5/r
    theta = 2*np.pi*dt/wave
    omega = 2*np.sin(theta/2)/dt
    beta = 2*np.arcsin(.5*omega/r)
    chi = m["epsilon_inf"]-1
    for p in m["poles"]:
        u = (2*np.pi*p["resonance_per_um"])**2
        chi += p["delta_epsilon"]*u/(u-omega**2-2j*np.pi*p["gamma_per_um"]*np.sin(theta)/dt)
    h = .112
    width = int(np.ceil(r*h+.5))
    fill = np.clip(r*h+.5-abs(np.arange(-width,width+1)),0,1)
    band = np.ones((3,len(fill)),complex)
    band[1] = (omega/r)**2*(1+fill*chi)-2
    band[1,[0,-1]] += np.exp(1j*beta)
    drive = np.zeros(len(fill),complex)
    drive[0] = 2j*np.sin(beta)
    field = solve_banded((1,1),band,drive)
    shift = 2j*(beta*(1.5*r-width)-2*np.pi*(1.5-h)/wave)
    return [(field[0]-1)*np.exp(shift),
            field[-1]*np.exp(2j*(2*np.pi*h/wave-beta*width))]


def vacuum(root, material):
    traces,hashes,yee,valid = [],[],[],[]
    goal = None
    for r in (160,320):
        path = root/f"r{r}"
        rec = read_film_result(path)
        meta = rec["metadata"]
        cfg = meta["config"]
        if (meta["solver"]!="Meep" or meta["actual_device"]!="CPU" or cfg["resolution"]!=r or
                cfg["interface_sampling"]!="tangential-cell-average" or meta["monitors_z_um"]!=[-1.5,1.5] or
                cfg["geometry"]["materials"]!=[material] or cfg["geometry"]["objects"][0]["size"]["z"]!=.224):
            raise ValueError("Unexpected vacuum experiment")
        def extract(series):
            rt = [np.array(series[k+"_real"])+1j*np.array(series[k+"_imag"]) for k in "rt"]
            return np.array([series[k] for k in "RTA"]+rt)
        exact = extract(rec["analytic"])
        if goal is not None:
            np.testing.assert_array_equal(exact,goal)
        goal = exact
        traces.append(extract(rec["measured"]))
        hashes.append(f.sha(path/"arrays.npz"))
        if len(rec["wavelength_um"])!=9:
            raise ValueError("Missing bins")
        valid.append(int(sum(rec["valid_bin"])))
        y = np.array([discrete(w,material,r) for w in rec["wavelength_um"]])
        yee.append(abs(y.T-traces[-1][3:]).max(axis=1))
    p,q = (4*traces[1][3:]-traces[0][3:])/3
    traces.append(np.array([abs(p)**2,abs(q)**2,1-abs(p)**2-abs(q)**2,p,q]))
    e = abs(np.array(traces)-goal)
    return dict(hashes=hashes,valid=valid,maximum=e.max(axis=2),yee=yee,
                improved=(e[1]<e[0]).sum(axis=1),within=(e<.002).sum(axis=2))


def assess(root):
    if f.sha(PLAN)!=PIN or f.sha(t.PLAN.with_name("thermal-product-mat01-protocol.json"))!=json.loads(
            PLAN.read_bytes())["prior"]:
        raise ValueError("Changed study")
    folder = root/"product"
    data = json.loads((folder/"analysis.json").read_bytes())
    study = app.example()
    if json.loads((folder/"input.json").read_bytes())!=study or f.sha(root/"temperature-freeze.json")!=t.FROZEN:
        raise ValueError("Changed input")
    settings = dict(temperature_c=45.,thickness_tolerance_nm=4.,minimum_power=.7,vacuum_control=True)
    if (data["settings"]!=settings or len(data["source"]["files"])!=5 or len(data["spectrum"])!=20
            or len(data["thickness"])!=20 or not data["optical_passed"] or data["secants_passed"]):
        raise ValueError("Changed example")
    for i,v in enumerate(data["source"]["files"]):
        x,y,h = t.table(root,i)
        if v["sha256"]!=h:
            raise ValueError("Source identity")
        np.testing.assert_array_equal(x,study["wavelength_um"])
        np.testing.assert_array_equal(y.T,[study["n"][i],study["k"][i]])
    frozen = json.loads((root/"temperature-freeze.json").read_bytes())
    actual = np.array([[v["fit_n"],v["fit_k"]] for v in data["holdouts"]])
    np.testing.assert_allclose(actual.reshape(3,20,2),frozen["series"]["blend"][1:4],rtol=0,atol=1e-12)
    prior = json.loads(gzip.decompress(t.PLAN.with_name("temperature-mat01.json.gz").read_bytes()))
    def signs(values):
        return "".join("+" if v["passed"] else "-" for v in values)
    checks = prior["checks"]["blend"]
    if (signs(data["holdouts"])!=checks["joint"] or any(
            signs(v for v in data["secants"] if v["quantity"]==name)!=ref[2]
            for name,ref in zip(("n","k","R"),checks["secants"],strict=True))):
        raise ValueError("Changed optical or secant decisions")
    rows = [(s["wavelength_um"],s["n"],s["k"],1,1.45,.224-.004,.224+.004) for s in data["spectrum"]]
    limits = tolerance(rows,data["thickness"])
    return dict(registration=PIN,code=f.sha(__file__),tolerance=limits,additional=tolerance(samples()),
                status=[v["status"] for v in data["thickness"]],analysis=f.sha(folder/"analysis.json"),
                vacuum=vacuum(folder,data["planar_film"]["material"]))


if __name__=="__main__":
    report = assess(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("xb") as out:
        out.write(gzip.compress(t.encode(report),mtime=0))
