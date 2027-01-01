"""Predict the blinded quarter-cell loaded displacement from independent cross sections."""
import json
from pathlib import Path
import sys

from scripts import ring_grid_z as z
from scripts.prepare_ring_grid_z import FORECAST, check_forecast
from scripts.ring_vertical_registration import case

PLAN = z.EV / "ring-quarter01.md"
TARGET = z.EV / "ring-quarter01.json"


def forecast(data, r, prior, project):
    parent = z.checked_parent(data, r)
    wavelength = prior["lambda_um"]
    crops = {}
    for radius in z.RADII:
        a, b = (case(parent, project, r, wavelength, offset, radius) for offset in (.25, .5))
        dn = {s or "straight": z.index_pair(a,b,s) for s in (None, "1", "-1")}
        crops[str(radius)] = dict(delta_n=dn, overlap=[
            [x["curved"][s]["mode"]["E_overlap"] for s in ("1","-1")] for x in (a,b)])
    spread = max(abs(crops["1.45"]["delta_n"][k] - crops["1.65"]["delta_n"][k])
                 for k in ("1","-1","straight"))
    if not spread <= .0008:
        raise ValueError("Unresolved guided crop")
    intervals = {}
    for label, branches in (("straight",("straight",)), ("with_bend",("1","-1"))):
        motion = [1000*prior["peaks_um"][1]*c["delta_n"][s]/ng
                  for c in crops.values() for s in branches for ng in prior["group_indices"]]
        intervals[label] = [min(motion), max(motion)]
    midpoint = {24:-2.8,28:4.3}[r]
    intervals["even_harmonic"] = [midpoint,midpoint]
    intervals["stationary"] = [0.,0.]
    return dict(lambda_um=wavelength, control=crops, max_crop_spread=spread, motion_nm=intervals)


def predict(data):
    check_forecast()
    project = z.verified(data/"loaded-ring-x-registration-preflight"/"ansys-loaded-ring.fsp",z.FSP_SHA)
    records = json.loads(FORECAST.read_bytes())["meshes"]
    return dict(parent=z.digest(FORECAST),plan=z.digest(PLAN),code=z.digest(__file__),
                meshes={str(r):forecast(data,r,records[str(r)],project) for r in (24,28)})


if __name__ == "__main__":
    result = predict(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    for mesh,row in result["meshes"].items():
        print(mesh,row["motion_nm"])
