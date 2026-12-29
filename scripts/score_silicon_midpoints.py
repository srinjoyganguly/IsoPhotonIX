"""Score frozen transfer estimates against the separate ISFH 295 K absorption curve."""
import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.check_silicon_reserved import DOC, digest
from scripts.check_silicon_transfer import score
from scripts.forecast_silicon_midpoints import PLAN, TARGET

FROZEN = "d3fff57a7d35cd56dd86b4ef5df4829aaab8637fb7da933dccb8bd38d75647cd"


def reference(path, expected):
    if digest(path)!=expected:
        raise ValueError("Different absorption data.")
    with ZipFile(path) as z:
        lines = z.read("alphaSi_data.txt").decode("latin1").splitlines()
    start = lines.index("lambda [nm]\talpha [1/cm]\turel(alpha) k=2 [%]")+1
    end = lines.index("lambda [nm]\tcT [1/K]",start)
    values = [line.split() for line in lines[start:end] if line.split() and line.split()[0].isdigit()]
    nm,alpha,percent = np.array(values,float).T
    sub = np.isin(nm,TARGET)
    np.testing.assert_array_equal(nm[sub],TARGET)
    k = alpha[sub]*TARGET*1e-7/(4*np.pi)
    # Check the same intensity attenuation by propagating a wave 1 µm in SI units.
    field = np.exp(-2*np.pi*k*1e-6/(TARGET*1e-9))
    np.testing.assert_allclose(field**2,np.exp(-alpha[sub]*1e-4),atol=1e-14,rtol=0)
    return k,percent[sub]/100


def evaluate(truth,u,model):
    result = score(truth,model["k"],u)
    summary = {k:result[k] for k in ("max_absolute","max_relative","central_absolute_relative",
                                     "both_endpoints","joint","throughout")}
    summary["within_reported_interval"] = result["in_expanded_interval"]
    if "low" in model:
        lo,hi = np.array(model["low"]),np.array(model["high"])
        if not np.all((lo<=model["k"]) & (hi>=model["k"])):
            raise ValueError("Inconsistent training envelope.")
        checks = [score(truth,x,u)["both_endpoints"] for x in (lo,hi)]
        summary["training_and_target_endpoints"] = np.all(checks,axis=0).tolist()
    return summary


def assess(path,forecast):
    if digest(forecast)!=FROZEN:
        raise ValueError("Forecast changed after registration.")
    fixed = json.loads(gzip.decompress(forecast.read_bytes()))
    plan = json.loads(PLAN.read_bytes())
    if digest(PLAN)!=fixed["protocol"] or fixed["nm"]!=TARGET.tolist():
        raise ValueError("Protocol or target wavelengths changed.")
    observed,u = reference(path,plan["isfh"])
    rows = {}
    for key,region in (("single_wafer",slice(None,-1)),("wafer_change",slice(-1,None))):
        arm = fixed[key]
        np.testing.assert_array_equal(arm["target_nm"],TARGET[region])
        models = {"wang_"+name:v for name,v in arm["models"].items()}
        models.update({name:dict(k=v["k"][region]) for name,v in fixed["forecasts"].items()})
        rows[key] = dict(nm=arm["target_nm"],models={
            label:evaluate(observed[region],u[region],model) for label,model in models.items()})
    return dict(protocol=digest(PLAN),forecast=FROZEN,reducer=digest(Path(__file__)),
                source=plan["isfh"],doi="https://doi.org/10.1063/1.4923379",
                limits=["absolute <= 0.0005","relative <= 0.15"],**rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    forecast = DOC/"silicon-midpoints-forecast.json.gz"
    result = assess(a.archive,forecast)
    with a.output.open("xb") as f:
        f.write(gzip.compress(json.dumps(result,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    for group in ("single_wafer","wafer_change"):
        for name,row in result[group]["models"].items():
            print(group,name,row["joint"],row["throughout"],row["max_absolute"],row["max_relative"])
