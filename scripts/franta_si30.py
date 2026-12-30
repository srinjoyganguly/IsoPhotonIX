"""Prepare matched native silicon spectra without access to reference model values."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from backend.causal_film import FilmStudy, example_film
from backend.film_results import validate_arrays
from backend.geometry_draft import evaluate_material
from backend.source_snapshot import verify_implementation

DOC = Path("docs/verification")
PLAN = DOC/"franta-si30-protocol.json"
FROZEN = DOC/"franta-si30-freeze.json"
PAST = DOC/"silicon-transfer-295.json.gz"
ROOT = Path("datasets/si30/franta")
R = (256,320)
D = (1/.81-1/.83)/3
W = 1/np.linspace(1/.83-D,1/.81+D,11)[::-1]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(ok):
    if not ok:
        raise ValueError("Unexpected silicon film input or result")


def config(mat, res):
    c = example_film().model_dump()
    g = c["geometry"]
    g["materials"] = [mat]
    g["objects"][0]["size"]["z"] = .35
    g["objects"][0].update(material_id=mat["id"],refractive_index=evaluate_material(mat,.82)["n"])
    c.update(wavelength_min_um=float(W[0]),wavelength_max_um=float(W[-1]),resolution=res,
             frequency_points=len(W),interface_sampling="tangential-cell-average")
    return FilmStudy.model_validate(c).model_dump()


def acquire(folder,c,worker):
    if worker and not folder.exists():
        folder.mkdir(parents=True)
        cfg = folder/"config.json"
        cfg.write_text(json.dumps(c,sort_keys=True))
        with (folder/"run.log").open("xb") as log:
            subprocess.run([worker,"-B","-m","backend.worker",cfg,folder],check=True,
                           stdout=log,stderr=subprocess.STDOUT,timeout=300)
    m = json.loads((folder/"metadata.json").read_bytes())
    require(m["config"]==c==json.loads((folder/"config.json").read_bytes())
            and m["actual_device"]=="CPU" and m["versions"]["meep"]=="1.35.0"
            and m["solver"]=="Meep" and m["monitors_z_um"]==[-1.5,1.5]
            and m["source_z_um"]==-2.25 and m["face_z_um"]==[-.175,.175])
    verify_implementation(folder,m["implementation_snapshot"])
    a = validate_arrays(folder,c)
    np.testing.assert_allclose(a["wavelength_um"],W,rtol=0,atol=1.e-14)
    require(a["valid_bin"].all() and all(d["steps"]==m["time_steps"] for d in m["stage_records"].values()))
    print(folder,m["time_steps"],m["total_seconds"],max(a["drift"]),flush=True)
    return a, m


def forecast(mat,w):
    out = [evaluate_material(mat,float(x)) for x in w]
    return np.array([complex(s["n"],s["k"]) for s in out])


def prepare(base,worker=None):
    require(digest(PLAN)=="fed076e5c95eb76bcc028999fee233aec3146a8f72383dfff2e380d1936df317"
            and digest(PAST)=="572d8868e1a4d03616b41d73e75b71d77c775fd3a537cd4b90663386900a7b1c")
    old = json.loads(gzip.decompress(PAST.read_bytes()))
    pin = DOC/"silicon-transfer-295-protocol.json"
    require(digest(pin)==old["protocol"])
    np.testing.assert_allclose(W[[2,8]],[.81,.83],rtol=0,atol=1e-15)
    data, ref, seal = {}, {}, dict(plan=digest(PLAN),script=digest(Path(__file__)))
    for key,name in zip("JS",("jellison-room-temperature.json","silicon-295K.json")):
        source = Path("examples/material-fit")/name
        require(digest(source)==json.loads(pin.read_bytes())["inputs"][name])
        table = json.loads(source.read_bytes())
        w = np.array(table["wavelength_um"])
        prior = old["transfer"][name]
        fit = prior["fit"]
        mat = dict(id="si",name="Silicon",model="lorentz",source=table["source"],
                   notes="Exploratory",reference_wavelength_um=.82,valid_band_um=w[[0,-1]].tolist(),
                   epsilon_inf=fit["epsilon_inf"],poles=fit["poles"])
        nk = forecast(mat,w)
        np.testing.assert_allclose(nk.imag[::2] if key=="J" else nk.imag[:5],
                                   prior["scores"]["predicted_k"],atol=1e-15,rtol=0)
        h = sha256()
        film = forecast(mat,W)
        for p in (w,nk,film,W):
            h.update(p.tobytes())
        native = []
        for res in R:
            folder = base/f"{key}{res}"
            a,m = acquire(folder,config(mat,res),worker)
            h.update((folder/"arrays.npz").read_bytes())
            h.update((folder/"config.json").read_bytes())
            impl = m["implementation_snapshot"]["sha256"]
            require(seal.setdefault("implementation",impl)==impl)
            for k in ("reference_dft_final","reference_dft_mid","reference_flux"):
                np.testing.assert_array_equal(a[k],ref.setdefault((res,k),a[k]))
            native.append(np.array([a["r"],a["t"]]))
        seal[key] = h.hexdigest()
        data[key] = (w,nk,np.array(table["n"])+1j*np.array(table["k"]),film,native)
    return data,seal


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker")
    p.add_argument("--root",type=Path,default=ROOT)
    args = p.parse_args()
    print(json.dumps(prepare(args.root,args.worker)[1],indent=1))
