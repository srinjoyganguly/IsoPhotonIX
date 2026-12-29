"""Freeze changes predicted from the straight and coupled dispersion before unblinding."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.measure_short_coupler import PLAN, BASE, control, digest
from scripts.measure_coupled_bloch import cases, stage, straight
from scripts.measure_circuit_bloch import phase_fit
from scripts.review_rail_offset import increment_frequency, invert


def baseline(m):
    cfg,ref=control(m)
    original=BASE/f"r{m}-n1"
    report=json.loads((original/"report.json").read_bytes())
    monitor=original/"left_lower-monitors.npz"
    if (not all(report["valid_bins"]) or not report["all_stages_settled"]
            or report["model"]!=cfg["model"] or report["ports"]!=cfg["input_ports"]
            or report["native_monitor_sha256"][monitor.name]!=digest(monitor)
            or report["arrays_sha256"]!=digest(original/"arrays.npz")):
        raise ValueError("Invalid baseline")
    with np.load(ref) as reference, np.load(monitor) as column, np.load(original/"arrays.npz") as full:
        signed=column["outgoing"]/reference["incident"][:,None]
        np.testing.assert_array_equal(reference["incident"],column["incident"])
        np.testing.assert_array_equal(signed,column["s"])
        np.testing.assert_array_equal(signed,full["s"][:,:,0])
        archived=np.array(report["s"])[:,:,0]
        np.testing.assert_array_equal(signed,archived[:,:,0]+1j*archived[:,:,1])
        for key in ("E","H"):
            np.testing.assert_array_equal(reference[key],column["reference_"+key])
    return signed


def verify(raw,cfg):
    t,e=raw["time"],raw["Ey_series"]
    s=cfg["sign"]
    if (not np.array_equal(t,np.arange(110.,196.25,.25))
            or e.shape!=(len(t),4 if s else 2) or not np.iscomplexobj(e)
            or not np.isfinite(e).all() or not np.all(np.abs(e[:,:2])>0)):
        raise ValueError("Bad signed trace")
    f=[phase_fit(t,z,*window) for z in e[:,:2].T for window in ((115,150),(160,195))]
    w=np.array([r["frequency"] for r in f]).reshape(2,2)
    near=e[(t>=160)&(t<=195)]
    x=w[0,1]
    delta=abs(x-increment_frequency(near[:,0],.25))
    d=dict(frequency=x, windows=np.max(abs(w[:,0]-w[:,1])), probes=np.max(abs(w[0]-w[1])),
           increment=delta, rms=max(r["rms_rad"] for r in f), envelope=min(r["envelope_ratio"] for r in f),
           step=max(r["max_sample_step_rad"] for r in f))
    gates=dict(positive=np.all(w>0),stable=d["windows"]<=2e-5,independent=d["probes"]<=2e-5,
               increment=delta<1e-11,rms=d["rms"]<=.01,envelope=d["envelope"]>=.9,alias=d["step"]<.95*np.pi)
    if s:
        norms=np.linalg.norm(near,axis=0)
        parity=np.linalg.norm(near[:,0]-s*near[:,1])/max(norms[:2])
        exterior=max(norms[2:]/norms[:2])
        field=np.stack([raw[k] for k in ("Ex","Ey","Ez","Hx","Hy","Hz")])
        if not np.iscomplexobj(field) or not np.isfinite(field).all():
            raise ValueError("Corrupt field section")
        energy=np.sum(abs(field[:3])**2,axis=(1,2))
        fraction=energy[1]/sum(energy)
        d.update(parity=parity,exterior=exterior,Ey=fraction)
        gates.update(parity=parity<=.06,exterior=exterior<=.2,polarization=fraction>=.65)
    else:
        m=cfg["mesh"]
        actual=abs(x-2*m*np.arcsin(.5*np.sin(np.pi*cfg["k"]/m)/3.48)/np.pi)
        d.update(analytic_difference=actual)
        gates.update(analytic=actual<=2e-5)
    return dict(d,failed=[k for k,v in gates.items() if not v])


def estimate(base,wave,n0,plus,minus):
    """Resolve the transmission block in the same/opposite Ey basis."""
    rad=2*np.pi*1.5/wave
    b,c=base[2:]
    u=(b+c)*np.exp(1j*rad*(n0-plus))
    v=(b-c)*np.exp(1j*rad*(n0-minus))
    return np.r_[base[:2]*np.exp(1j*rad*n0),(u+v)/2,(u-v)/2]


def forecast(root):
    records,series=[],[]
    matrix=cases()
    for i,cfg in enumerate(matrix):
        row,path=stage(root,i,cfg)
        with np.load(path) as raw:
            series.append(verify(raw,cfg))
        records.append(row)
    output={}
    for m in (16,20):
        uniform=[v for v,c in zip(series,matrix) if c["mesh"]==m and not c["sign"]]
        repeat=abs(uniform[0]["frequency"]-uniform[1]["frequency"])
        base=baseline(m)
        channels=[]
        for j,(wave,n0) in enumerate(straight(m)):
            pair=[]
            for s in (1,-1):
                ids=[i for i,c in enumerate(matrix) if (c["mesh"],c["sign"],c["pulse"])==(m,s,1/wave)]
                f=[series[i]["frequency"] for i in ids]
                ks=[matrix[i]["k"] for i in ids]
                fit=invert(f,ks,wave,.00065)
                pair.append(dict(fit,cycles_per_um=ks,stages=ids))
            ok=(repeat<=2e-5 and all(not v["failed"] for v in uniform)
                and all(p["interpolation"] and all(not series[i]["failed"] for i in p["stages"]) for p in pair))
            prediction=None
            if ok:
                y=estimate(base[j],wave,n0,*[p["index"] for p in pair])
                prediction=np.stack([y.real,y.imag],axis=-1).tolist()
            channels.append(dict(wavelength_um=wave,straight=n0,parities=pair,eligible=ok,predicted=prediction))
        output[m]=dict(repeat=repeat,channels=channels)
    identity=sha256("".join(digest(root/f"band{i}.json") for i in range(len(matrix))).encode()).hexdigest()
    return dict(protocol=digest(PLAN),prediction_code=digest(Path(__file__)),stages=identity,
                summed_seconds=sum(r["seconds"] for r in records),steps=sum(r["steps"] for r in records),
                peak_KiB=max(r["peak_KiB"] for r in records),traces=series,models=output)


def encoded(data):
    return gzip.compress((json.dumps(data,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n").encode(),mtime=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data=forecast(a.root)
    with a.output.open("xb") as f:
        f.write(encoded(data))
    print([(i,t["failed"]) for i,t in enumerate(data["traces"]) if t["failed"]])
    for m,r in data["models"].items():
        print(m,[(t["eligible"],[p["index"] for p in t["parities"]]) for t in r["channels"]])
