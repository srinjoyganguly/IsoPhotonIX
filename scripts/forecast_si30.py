"""Freeze silicon predictions at a transmission anchor and twelve midpoint wavelengths."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import check_silicon_reserved as material
from scripts import check_silicon_transfer as transfer
from scripts.check_silicon_reserved import DOC, ROOT, checked, digest
from scripts.forecast_silicon_local import save

PLAN = DOC/"anchor-si30-protocol.json"
INPUTS = DOC/"silicon-midpoints-protocol.json"
GRID = range(570,691,10)
HOLD = GRID[1::3]
TARGETS = [633,*range(575,686,10)]


def tables(base):
    old = base/"checkpoint-items-1-5"
    archive = base/"local-qualification-inputs/silicon-source-tables"
    paired = old/"jellison-paired-limits/jellison_1992__k_100.csv"
    for label,name,path in [
        ("J","jellison-room-temperature",old/"jellison-source.yml"),
        ("S","silicon-295K",archive/"Schinke.yml"),
        ("G","green-control",archive/"Green-2008.yml")
    ]:
        src = json.loads((ROOT/"examples/material-fit"/(name+".json")).read_bytes())
        yield label, material.table(path, src, src["transcription_sha256"], GRID, paired if label=="J" else None)


def forecast(table, targets):
    x = np.array([w for w in GRID if w not in HOLD])
    data = material.readings(table)
    values = np.array([data[w][1] for w in x])
    result = {k:dict(k=v.tolist()) for k,v in transfer.absorption_models(x,values,np.asarray(targets)).items()}
    for method in material.METHODS:
        fitted, score = material.fit(table, method)
        if score["trained_nm"]!=x.tolist():
            raise ValueError("Unexpected calibration grid")
        nk = material.predict(fitted, np.asarray(targets)/1000)
        result[method] = dict(k=nk[:,1].tolist(),fit=score)
    return result


def freeze(base):
    checked(PLAN,"d45443c5a5624dea225670b17fe98b0e3648ecac3ee1ad272bcbe8b242a9db01")
    sources = [Path(__file__),Path(material.__file__),Path(transfer.__file__),
               *(ROOT/"backend"/(name+".py") for name in ("material_fit","material_fit_refinement","geometry_draft"))]
    models,inputs = {},{}
    for name,table in tables(base):
        inputs[name] = table["transcription_sha256"]
        models[name] = forecast(table,TARGETS)
    return dict(plan=digest(PLAN),numpy=np.__version__,inputs=inputs,code={p.name:digest(p) for p in sources},
                validation=list(HOLD),targets=TARGETS,models=models,isfh=json.loads(INPUTS.read_bytes())["isfh"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--base",type=Path,default=ROOT/"datasets")
    a = p.parse_args()
    save(a.output,freeze(a.base))
