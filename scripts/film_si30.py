"""Check film exports and quantify the effect of thickness uncertainty at 633 nm."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

from backend import geometry_draft, thin_film
from scripts import score_si30 as s
from scripts.forecast_si30 import DOC, checked, digest, save

PLAN = DOC/"film-si30-protocol.json"
FORECAST = DOC/"anchor-si30-forecast.json.gz"
LAMBDA = .633  # vacuum µm
DELTA = .13
THICK = s.average().ravel()+s.DH
TARGET = s.T.ravel()


def independent(index,h):
    # Unit incident E, positive imaginary index. Match E,H at both faces.
    p = np.exp(2j*np.pi*index*h/LAMBDA)
    m = [[1,-1,-p,0],[-1,-index,index*p,0],[0,p,1,-1],[0,index*p,-index,-1]]
    r,_,_,t = np.linalg.solve(m,[-1,-1,0,0])
    return r,t,abs(r)**2,abs(t)**2,1-abs(t)**2-abs(r)**2


def series(index,h):
    a = (1-index)/(1+index)
    p = np.exp(2j*np.pi*index*h/LAMBDA)
    t = (1-a*a)*p/(1-(a*p)**2)
    r = a*(1-p*p)/(1-(a*p)**2)
    return r,t,abs(r)**2,abs(t)**2,1-abs(t)**2-abs(r)**2


def detached(cfg,result):
    with ZipFile(io.BytesIO(thin_film.film_export(cfg))) as z:
        row, = result["samples"]
        _,values = csv.reader(io.StringIO(z.read("spectrum.csv").decode()))
        expected = [LAMBDA, row["n"],row["k"],row["R"],row["T"],row["A"],*row["r"],*row["t"]]
        if (list(map(float,values))!=expected or json.loads(z.read("input.json"))!=cfg
                or json.loads(z.read("result.json"))!=result):
            raise ValueError("Export mismatch")
        cell, = json.loads(z.read("film.ipynb"))["cells"]
        if cell["cell_type"]!="code":
            raise ValueError("No executable cell")
        for command in (["film.py"],["-c","".join(cell["source"])]):
            # A fresh interpreter and working tree for each standalone replay.
            with tempfile.TemporaryDirectory() as d:
                for name in ("backend/__init__.py","backend/thin_film.py","backend/geometry_draft.py",
                             "input.json","film.py"):
                    z.extract(name,d)
                subprocess.run([sys.executable,"-E","-S","-B",*command],cwd=d,
                               check=True,timeout=15,stdout=subprocess.DEVNULL)
                if json.loads((Path(d)/"replayed.json").read_bytes())!=result:
                    raise ValueError("Replay mismatch")


def sensitivity(index):
    # T = C I / |1-b I exp(iωh)|² where I = exp(-qh) is one-pass intensity.
    # The independent phase extrema increase with I for |b|I < 1.
    b = ((1-index)/(1+index))**2
    q,w = 4*np.pi/LAMBDA*np.array([index.imag,index.real])
    h = THICK[:,None]+np.linspace(-DELTA,DELTA,4097)
    I = np.exp(-q*h)
    a = abs(b)*I[:,0]
    C = abs(1-b)**2
    low = C*I[:,-1]/(1+abs(b)*I[:,-1])**2
    high = C*I[:,0]/(1-a)**2
    t = series(index,h)[3]
    if not (np.all(t>=low[:,None]) and np.all(t<=high[:,None])):
        raise ValueError("Round-trip sum outside phase enclosure")
    # |d log T/dh| <= q + 2 |b|I |q-iω|/(1-|b|I). Any point is within
    # half a grid step of a sample. Outward allowance for double precision.
    eps = (q+2*a*np.hypot(q,w)/(1-a))*DELTA/4096+1e-12
    inside = (t.min(1)<=TARGET)&(t.max(1)>=TARGET)
    outside = (t.min(1)*np.exp(-eps)>TARGET)|(t.max(1)*np.exp(eps)<TARGET)
    err = t/TARGET[:,None]-1.
    best = float(abs(err).max(0).min())
    pad = float(np.max(high*np.expm1(eps)/TARGET))
    nominal = err[:,2048]
    incoherent = C*I[:,2048]/(1-(abs(b)*I[:,2048])**2)
    thick = s.transmission(THICK-s.DH,index.imag)
    return dict(index=[index.real,index.imag],relative_T_error=nominal.tolist(),
                peak_abs_relative_T_error=[float(max(abs(z))) for z in
                    (nominal,incoherent/TARGET-1,thick/TARGET-1)],
                independent_phase="".join(str(int(v)) for v in ((low<=TARGET)&(TARGET<=high))),
                thickness="".join("1" if y else "0" if n else "?" for y,n in zip(inside,outside)),
                common_minimax=[max(0.,best-pad),best+1e-12])


def check(label,forecast,hasher):
    fit = forecast["fit"]
    mat = dict(id="silicon",name="Silicon",model="lorentz",source=label,
               notes="Frozen sensitivity study",reference_wavelength_um=LAMBDA,
               valid_band_um=[.57,.69],epsilon_inf=fit["epsilon_inf"],poles=fit["poles"])
    worst = 0.
    for h in THICK:
        cfg = dict(material=mat,thickness_um=float(h),incident_index=1.,substrate_index=1.,
                   wavelengths_um=[LAMBDA])
        result = thin_film.film_spectrum(cfg)
        v, = result["samples"]
        index = complex(v["n"],v["k"])
        if index.imag!=forecast["k"][0]:
            raise ValueError("Forecast changed")
        app = [complex(*v[k]) for k in ("r","t")]+[v[k] for k in ("R","T","A")]
        for solver in (independent,series):
            expected = solver(index,h)
            np.testing.assert_allclose(app,expected,atol=1e-12,rtol=0)
            worst = max(worst,float(np.max(abs(np.subtract(app,expected)))))
        detached(cfg,result)
        hasher.update(json.dumps([cfg,result],sort_keys=True).encode())
    return dict(qualified=fit["qualified"],solver_error=worst,**sensitivity(index))


def audit():
    checked(PLAN,"3d2507acd374673b54e1bedb7e9e849cb74b7487cfc911eadf5fa826535e6bfa")
    if digest(FORECAST)!=s.FROZEN:
        raise ValueError("Forecast mismatch")
    models = json.loads(gzip.decompress(FORECAST.read_bytes()))["models"]
    hashed = hashlib.sha256()
    rows = {k+"_"+p:check(k+"_"+p,models[k][p],hashed) for k in "JSG" for p in ("fixed","refined")}
    codes = [Path(p) for p in (__file__,thin_film.__file__,geometry_draft.__file__,s.__file__)]
    return dict(protocol=digest(PLAN),forecast=s.FROZEN,code={p.name:digest(p) for p in codes},
                numpy=np.__version__,python=sys.version.split()[0],input_result_sha256=hashed.hexdigest(),
                scope="54 independent checks and 108 separate Python/code-cell replays without Jupyter. "
                      "Relative T errors vs NIST Table 1 in printed order. Peak errors for coherent, "
                      "phase average and thick limit using measured R. Masks 1 inside, 0 outside, ? undecided. "
                      "Common minimax bounds are for coherent relative T only. No coverage inference.",
                models=rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    result = audit()
    save(args.output,result)
    print(json.dumps(result["models"],indent=2))
