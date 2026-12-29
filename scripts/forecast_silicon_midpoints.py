"""Generate all silicon transfer predictions without opening the ISFH target archive."""
import argparse
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from scripts import check_silicon_transfer as wang
from scripts import check_silicon_reserved as passive
from scripts.check_silicon_reserved import DOC, ROOT, checked, digest, fit, predict

PLAN = DOC/"silicon-midpoints-protocol.json"
TARGET = np.arange(745,836,10)


def envelope(train, k, u, test):
    """Exact corner extrema for an interval-valued positive absorption fit.

    Predicted sqrt(alpha) is linear in the training sqrt(alpha). Squaring
    preserves these extrema only when all corner predictions are positive.
    """
    nominal = wang.absorption_models(train,k,test)
    if u.shape!=k.shape or not np.all((u>0)&(u<1)):
        raise ValueError("Invalid training uncertainty.")
    corners = np.array(list(product((-1,1),repeat=len(train))))
    values = (1+np.vstack((np.zeros(len(train)),corners))*u)*k
    x = 1000/train
    centered = x-x.mean()
    weights = 1/len(x)+np.outer(1000/test-x.mean(),centered)/(centered@centered)
    scale = 4*np.pi*1e7
    amplitude = np.sqrt(values*scale/train)@weights.T
    if not np.all(amplitude>0):
        raise ValueError("Positive absorption branch lost.")
    linear = values@np.stack([np.interp(test,train,row) for row in np.eye(len(x))])
    model = dict(root_absorption=amplitude**2*test/scale,linear_k=linear)
    result = {}
    for key,v in model.items():
        np.testing.assert_allclose(nominal[key],v[0],atol=1e-14,rtol=0)
        result[key] = dict(k=v[0].tolist(),low=v[1:].min(0).tolist(),high=v[1:].max(0).tolist())
    return dict(training_nm=train.tolist(),target_nm=test.tolist(),corners=len(corners),models=result)


def generate(green,transmission):
    plan = json.loads(PLAN.read_bytes())
    if wang.TRANSCRIPT!=plan["wang"]:
        raise ValueError("Different Wang transcript.")
    wave,k,u,_ = wang.read_table(transmission)
    first = envelope(wave[:-1],k[:-1],u[:-1],TARGET[:-1])
    last = envelope(wave,k,u,TARGET[-1:])
    folder = ROOT/"examples/material-fit"
    base = json.loads((folder/"green-control.json").read_bytes())
    compilation = passive.table(green,base,plan["green"],wave)
    jellison = json.loads(checked(folder/"jellison-room-temperature.json",plan["jellison"]))
    original = json.loads(gzip.decompress((DOC/"silicon-transfer-295.json.gz").read_bytes()))
    forecasts = {}
    for method,source,key in (("fixed",compilation,"green_fixed"),("refined",compilation,"green_refined"),
                              ("refined",jellison,"jellison_refined")):
        material,record = fit(source,method)
        if source is jellison and record!=original["transfer"]["jellison-room-temperature.json"]["fit"]:
            raise ValueError("Original Jellison fit changed.")
        forecasts[key] = dict(fit=record,k=predict(material,TARGET/1000)[:,1].tolist())
    train = forecasts["green_fixed"]["fit"]["trained_nm"]
    if train!=forecasts["green_refined"]["fit"]["trained_nm"] or set(train)&set(TARGET):
        raise ValueError("Different compilation training split.")
    lookup = passive.readings(compilation)
    forecasts["green_linear"] = dict(k=np.interp(TARGET,train,[lookup[w][1] for w in train]).tolist())
    sources = [Path(__file__),Path(wang.__file__),Path(passive.__file__),ROOT/"backend/material_fit.py",
               ROOT/"backend/material_fit_refinement.py",ROOT/"backend/geometry_draft.py"]
    return dict(protocol=digest(PLAN),code={p.name:digest(p) for p in sources},numpy=np.__version__,
                nm=TARGET.tolist(),single_wafer=first,wafer_change=last,forecasts=forecasts)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("green","wang","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    content = json.dumps(generate(a.green,a.wang),allow_nan=False,separators=(",",":"))
    with a.output.open("xb") as out:
        out.write(gzip.compress(content.encode(),mtime=0))
