"""Keep the measured scalar, interpolation forecast and native field update separate."""
import argparse
import gzip
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import assess_evanescent_meep as optics
from scripts import measure_tir_readout as run
from scripts.measure_tir_rotation import DOC, KINDS, dielectric, sha


def predict(epsilon, axis, distance):
    """Inverse diagonal at the query, in cells from the lower metallic wall."""
    q = 1/np.asarray(epsilon)
    mixed = q + (np.arange(3)!=axis)*max(1-distance,0)*(1-q)
    return np.r_[mixed, 3/mixed.sum()]


def holdout(data, axis):
    keys = [[*e,m,p,s,edge,d] for e,m,p,s,edge,d in product(
        ((2.89,)*3,run.DIAG), (50,70), (0,1), (1,-1), (-1,1), run.DIST)]
    np.testing.assert_array_equal(data[:,:8],keys)
    measured = data[:,8:]
    if measured.shape!=(160,4) or not np.isfinite(measured).all():
        raise ValueError("Missing probes.")
    predicted = []
    bulk,constant = [],[]
    for key,obs in zip(keys,measured,strict=True):
        eps,edge,d = key[:3],key[6],key[7]
        predicted.append(predict(eps,axis,d if edge<0 else 1.))
        if edge<0 and d<1:
            bulk.append(abs(obs[3]-predict(eps,axis,1.)[3]))
            if d!=.5:
                constant.append(abs(obs[3]-predict(eps,axis,.5)[3]))
    errors = abs(predicted-measured)
    on = np.array(keys)[:,4].astype(bool)
    delta = abs(measured[on]-measured[~on]).max()
    return dict(samples=len(keys),max_errors=errors.max(axis=0).tolist(),pml_delta=float(delta),
        bulk_min=float(min(bulk)),constant_min=float(min(constant)),
        passed=bool(max(delta,errors.max())<=1e-8<min(*bulk,*constant)))


def compare(a, b, pose, m, kind):
    """Use actual owned coordinates for optical epsilon_z. Never substitute the interpolant."""
    sign = 1 if pose[1]=="+" else -1
    def check(key,locations):
        valid = abs(abs(locations)-.115)>1.25/m
        np.testing.assert_array_equal(a[key],sign*locations[valid])
        np.testing.assert_array_equal(a[key],b[key])
    check("centers",-4+(np.arange(8*m)+.5)/m)
    check("owned",np.arange(-4*m+1,4*m+1)/m)
    expected = 1/dielectric(kind,a["owned"])
    error = float(max(abs(a["inverse"]-expected)))
    harmonic = predict(run.DIAG,"xy".index(pose[0]),1.)[3]
    bulk = np.where(dielectric(kind,a["centers"])==1,1.,harmonic)
    forecast = bulk.copy()
    if bulk[0]!=1:
        forecast[0] = predict(run.DIAG,"xy".index(pose[0]),.5)[3]
    scalar = float(max(abs(a["epsilon"]-bulk)))
    interpolation = float(max(abs(a["epsilon"]-forecast)))
    def relative(w,c):
        def values(data):
            return np.concatenate([data[f"window{w}_plane{j}_{c}"] for j in range(6)])
        x,y = values(a),values(b)
        return float(np.linalg.norm(x-y)/np.linalg.norm(y))
    for w,j,c in product(range(2),range(6),"xyw"):
        key = f"window{w}_plane{j}_{c}"
        np.testing.assert_array_equal(a[key],b[key])
    drift = [relative(w,c) for w,c in product(range(2),"EH")]
    return dict(owned=len(expected),inverse_error=error,ez_pass=error<=1e-8,
        scalar_error=scalar,scalar_pass=scalar<=1e-8,low_scalar=float(a["epsilon"][0].real),
        forecast_error=interpolation,forecast_pass=interpolation<=1e-8,
        relative_EH=drift,field_pass=max(drift)<=1e-6)


def review(control,root):
    ref = DOC/"tir-rotation.json.gz"
    audit = DOC/"fdfd-evanescent-audit.json"
    prior = json.loads(gzip.decompress(ref.read_bytes()))
    if (sha(ref)!=json.loads(run.PLAN.read_bytes())["control"] or
        sha(audit)!=json.loads(run.old.PLAN.read_bytes())["fdfd"] or
        sha(Path(run.old.__file__))!=prior["acquisition"] or sha(Path(optics.__file__))!=prior["baseline"]):
        raise ValueError("Changed reference.")
    result = dict(protocol=sha(run.PLAN),reduction=sha(Path(__file__)),control=sha(ref),
        acquisition=sha(Path(run.__file__)),meep=run.mp.__version__,edges=[],stages=[],comparisons=[])
    for pose in run.POSES:
        for kind,m in [("edges",0),*product(KINDS,(40,80))]:
            stage = run.stage(root,pose,m,kind,verify=True)
            stamp = {k:stage[k] for k in ("pose","sha256","cpu_wall_s","peak_KiB")}
            rel = Path(pose)/f"{kind}-{m}"/"arrays.npz"
            with np.load(root/rel) as raw:
                if not m:
                    result["edges"].append(dict(**stamp,**holdout(raw["probes"],"xy".index(pose[0]))))
                    continue
                pin, = (r for r in prior["stages"] if (pose,kind,m)==(r["pose"],r["case"],r["mesh"]))
                if (sha(control/rel)!=pin["sha"] or stage["actual_dt_um_c"]!=.5/m or
                        stage["windows"]!=[[2*m*t,t] for t in (107,147)]):
                    raise ValueError("Mismatched native capture.")
                with np.load(control/rel) as old:
                    row = compare(raw,old,pose,m,kind)
                if row["scalar_error"]!=stage["maximum_bulk_epsilon_error"]:
                    raise ValueError("Wrong scalar measurement.")
                result["stages"].append(dict(**stamp,mesh=m,case=kind,**row))
        with TemporaryDirectory(dir=root) as folder:
            file = Path(folder)/"optics.json"
            optics.main(root/pose,audit,file)
            rows = json.loads(file.read_bytes())["controls"]
            print("Temporary comparison bytes",file.stat().st_blocks*512,file.stat().st_size)
        for row in rows:
            m,kind = row["resolution_cells_per_um"],row["case"]
            pin, = (r for r in prior["comparisons"] if (pose,kind,m)==(r["pose"],r["case"],r["mesh"]))
            new,old = row["windows"][-1],pin["late"]
            amp = max(abs(complex(*old[k])-complex(*new[k])) for k in ("r","t"))
            power = max(abs(old[k]-new[k]) for k in ("R","T"))
            result["comparisons"].append(dict(pose=pose,mesh=m,case=kind,
                amplitude=amp,power=power,same=amp<=.01 and power<=.005,original=pin["qualified"],
                gates=row["gates"],qualified=row["qualified"],optics=row["optical_gates_pass"],
                late={k:new[k] for k in old}))
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("control","root","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    receipt = json.dumps(review(a.control,a.root),separators=(",",":"),allow_nan=False)
    with a.output.open("xb") as out:
        out.write(gzip.compress(receipt.encode(),mtime=0))
