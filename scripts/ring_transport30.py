"""Predict rigid vertical registration shifts using straight measurements only."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import review_ring_grid_z as z

PLAN = z.spec.EV/"ring-transport30-protocol.json"
SHA = "4d920c9faa8e96c2d07a1b08308d08e6c78dc9a3b79599affa2effd868bd0a7e"
R = 3.1


def orders(w, anchors):
    """Relative round trips as a function of inverse wavelength, without an absolute order."""
    x, y, t = 1/np.asarray(anchors)
    v = 1/w
    return (v-y)*(v-t)/((x-y)*(x-t)) - (v-x)*(v-y)/((t-x)*(t-y))


def crossing(w, y):
    if (not np.isfinite(y).all() or not np.all(np.diff(y)<0) or not y[0]>0>y[-1]):
        return None
    x = float(np.interp(0.,y[::-1],w[::-1]))
    a,b = w[0],w[-1]
    for _ in range(60):
        p = (a+b)/2
        if np.interp(p,w,y)>0:
            a = p
        else:
            b = p
    z.require(abs(x-(a+b)/2)<=1e-12, "Inconsistent inverse")
    return x


def predict(anchors, a, b, shifts):
    center = anchors[1]
    half = min(np.diff(anchors))/2
    use = abs(z.WAVES-center)<=half
    w = z.WAVES[use]
    z.require(len(w)>2 and center in w and len(shifts)==4, "Invalid anchors")
    parent = orders(w,anchors)
    table = {"preserve_beta":[], "parent_delay":[], "bend":[]}
    valid = bool(np.all(a["valid"][use]&b["valid"][use]))
    def add(name, residual):
        root = crossing(w,residual) if valid else None
        table[name].append(None if root is None else round(1000*(root-center),10))
    for old in a["beta"][:,use]:
        for new in b["beta"][:,use]:
            add("preserve_beta",new-np.interp(center,w,old))
            delay = parent+R*(new-old)
            add("parent_delay",delay)
            for delta in shifts:
                add("bend",delay+R*(2*np.pi/w)*delta)
    z.require([len(row) for row in table.values()]==[9,9,36],"Missing straight intervals")
    return dict(all_valid=valid, bins=len(w), shifts_nm=table)


def run(data):
    z.require(z.digest(PLAN)==SHA and all(z.digest(Path(k))==v for k,v in z.record(PLAN)["inputs"].items()),
              "Changed transport code or forecast")
    z.spec.check_forecast()
    meshes = {}
    for r in (24,28):
        parent, new = z.checked_parent(data,r), data/"ring-grid-z"/str(r)
        info = z.record(z.spec.FORECAST)["meshes"][str(r)]
        anchors = info["peaks_um"]
        corrections = {k+"/"+s:v["delta_n"][s]-v["delta_n"]["straight"]
                       for k,v in info["control"].items() for s in ("1","-1")}
        cases = {}
        for role in z.ROLES[:2]:
            controls, pins = [], []
            for folder,height in ((parent,.5),(new,0)):
                rec, path = z.read(folder,z.key(r,role))
                g = rec["config"]["geometry"]
                z.require(g["resolution"]==r and g["vertical_center_shift_cells"]==height,
                          "Changed control")
                pins.append([z.digest(path.with_suffix(".json")),z.digest(path)])
                controls.append(z.straight(z.native(folder,r,role)))
            cases[role] = dict(receipt_and_raw=pins, **predict(anchors,*controls,list(corrections.values())))
        meshes[str(r)] = dict(anchors_um=anchors, delta_n=corrections, cases=cases)
    return dict(plan=SHA, implementation=z.digest(Path(__file__)), meshes=meshes,
                order="Outer half prefix, inner zero prefix (80,90,100 percent each), bend keys innermost.")


def score(prediction, measured):
    z.require(measured["eligible"] is True and measured["source"]==z.digest(Path(z.__file__)),
              "Ineligible measurements")
    out = {}
    for r,p in prediction["meshes"].items():
        row = measured["meshes"][r]
        z.require([q["wavelength_um"] for q in row["half"]["peaks"]]==p["anchors_um"]
                  and row["zero_minus_half"]["central_qualified"], "Anchor or temporal gate")
        shift = row["zero_minus_half"]["central_shift_nm"]
        verdict = {}
        for name in ("preserve_beta","parent_delay","bend"):
            values = [x for case in p["cases"].values() for x in case["shifts_nm"][name]]
            good = [x for x in values if x is not None]
            worst = max((abs(x-shift) for x in good),default=None)
            verdict[name] = dict(valid=len(good), total=len(values), worst_nm=worst,
                                 range_nm=[min(good),max(good)] if good else None,
                                 passed=len(good)==len(values) and worst is not None and worst<=.30)
        out[r] = dict(observed_nm=shift, tests=verdict)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("forecast",type=Path)
    parser.add_argument("--score",type=Path)
    args=parser.parse_args()
    result=run(args.data.resolve())
    def save(path,record):
        body=json.dumps(record,allow_nan=False,separators=(",",":")).encode()
        with path.open("xb") as f:
            f.write(gzip.compress(body,mtime=0))
    if args.score:
        z.require(result==json.loads(gzip.decompress(args.forecast.read_bytes())), "Changed forecast")
        measured=PLAN.with_name("ring-grid-z-result.json.gz")
        tests=score(result,json.loads(gzip.decompress(measured.read_bytes())))
        save(args.score,dict(forecast=z.digest(args.forecast),measured=z.digest(measured),results=tests))
        print(tests)
    else:
        save(args.forecast,result)
        for r,m in result["meshes"].items():
            for k in ("preserve_beta","parent_delay","bend"):
                vals=[v for a in m["cases"].values() for v in a["shifts_nm"][k] if v is not None]
                print(r,k,len(vals),(min(vals),max(vals)) if vals else None)
