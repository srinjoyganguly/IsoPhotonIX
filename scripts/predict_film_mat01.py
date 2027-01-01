"""Freeze independent Yee predictions and mesh selections before native refinement."""
import json
from pathlib import Path
import sys

import numpy as np
from scripts import flux_si30 as f

PLAN = f.PLAN.with_name("refine-film-mat01-plan.json")
PIN = "898462fa250f0c7a4c832dce461b68419286a8c7150e4d03d9b6dd803368cfcd"
TEMPERATURES = (25,35,45,55,65)
MESHES = (320,480,640)


def plan():
    if f.sha(PLAN)!=PIN:
        raise ValueError("Different registration")
    return json.loads(PLAN.read_bytes())


def observable(rt):
    r,t = np.moveaxis(rt,-2,0)
    R,T = abs(r)**2,abs(t)**2
    return np.stack([R,T,1-R-T,r,t],axis=-2)


def crossings(steps,mask):
    if not len(steps) or not np.all(np.diff(steps)==1) or steps.shape!=mask.shape:
        raise ValueError("Expected a consecutive sweep")
    result = dict(first=None,contiguous=None,
                  reversals=steps[1:][mask[:-1]&~mask[1:]].tolist())
    if np.any(mask):
        result["first"] = int(steps[mask][0])
    if mask[-1]:
        result["contiguous"] = int(steps[~mask][-1]+1 if not np.all(mask) else steps[0])
    return result


def forecast(product,dest):
    from scripts import thermal_product_mat01 as t
    from backend.project import normalize_project
    from backend.causal_film import FilmStudy
    from pydantic import ValidationError
    spec = plan()
    main,original = product/"analysis.json",product/"r320"
    if (spec["forecast"]!=f.sha(t.__file__) or f.sha(main)!=spec["series"]
            or f.sha(original/"config.json")!=spec["config"]
            or f.sha(original/"arrays.npz")!=spec["reference"]):
        raise ValueError("Wrong inputs")
    baseline = json.loads(main.read_bytes())
    original_cfg = FilmStudy.model_validate_json((original/"config.json").read_bytes())
    dest.mkdir()
    records = {}
    with np.load(original/"arrays.npz") as recorded:
        wave = recorded["wavelength_um"]
    for temp in TEMPERATURES:
        settings = dict(baseline["settings"],temperature_c=float(temp))
        data = t.app.analyse(t.app.example(),**settings)
        for key in ("optical_passed","secants_passed","holdouts","secants","endpoint_fits"):
            if json.loads(json.dumps(data[key]))!=baseline[key]:
                raise ValueError("Different optical holdouts")
        cfg = normalize_project(data["vacuum_project"]).compile("film-1")
        if temp==45 and cfg.model_dump()!=original_cfg.model_dump():
            raise ValueError("Baseline changed")
        material = data["planar_film"]["material"]
        if cfg.geometry["materials"]!=[material] or cfg.geometry["objects"][0]["size"]["z"]!=.224:
            raise ValueError("Different film")
        film = dict(data["planar_film"],incident_index=1.,substrate_index=1.,wavelengths_um=wave.tolist())
        table = t.app.film_spectrum(film)["samples"]
        exact = np.array([[complex(*s[k]) for s in table] for k in "rt"])
        allowed = []
        for r in range(16,321):
            try:
                FilmStudy.model_validate(dict(cfg.model_dump(),resolution=r))
            except ValidationError as exc:
                if not any(m in str(exc) for m in ("at least six cells","at least ten cells","time step")):
                    raise
            else:
                allowed.append(r)
        steps = np.array(allowed+list(range(321,641)))
        if 319 not in allowed or 320 not in allowed:
            raise ValueError("Missing legal controls")
        predicted = np.array([[t.discrete(w,material,r) for w in wave] for r in steps]).transpose(0,2,1)
        err = abs(observable(predicted)-observable(exact))
        if not np.isfinite(err).all():
            raise ArithmeticError("Invalid prediction")
        ok = np.all(err<.002,axis=(1,2))
        status = crossings(steps,ok)
        selected = set(MESHES)
        if temp==45:
            selected.add(319)
            for key in ("first","contiguous"):
                edge = status[key]
                if edge:
                    selected.update(r for r in (edge-1,edge) if r in steps)
        path = dest/f"{temp}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream,wave=wave,steps=steps,exact=exact,prediction=predicted)
        status.update(allowed=[allowed[0],allowed[-1]],legal_passes=int(ok[:len(allowed)].sum()),
                      selected=sorted(selected))
        records[temp] = dict(summary=status,sha=f.sha(path),material=material)
        print(temp,status,flush=True)
    f.write(dest/"index.json",dict(temperatures=records,plan=PIN,forecast=f.sha(__file__)))
    print(f.sha(dest/"index.json"),flush=True)


if __name__=="__main__":
    forecast(Path(sys.argv[1]),Path(sys.argv[2]))
