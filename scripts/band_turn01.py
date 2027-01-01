"""Forecast from truncated loaded records in a separate process before evaluating."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import loaded_ring_x_spectra as native
from scripts.pair_turn01 import axis, check, digest, predict
from scripts.turn01 import arc, PINS

W = native.WAVES
PLAN = "2eaf3085e591c3ca6580420893681dd28cbf1c25f4def15f86548daf56f4e678"
PARENT = "623ad625e218f0547fa747ec255538464d5aae8975eba91814a809acdfef110c"
SHIFTS = (-1,0,1)
STEPS = (12,16)
LONG = (20,24,28)
EXTENT = "751f01fd3be33af6d53f831a52ef122d777c04a61fb15acad1fa8dba665186cb"


def cases():
    for r in (24,28):
        for j in range(3):
            yield r,j,f"{r}-{j}"


def locate(root,r,j):
    return (root/"ring-grid-z"/str(r),root/"ring-quarter01"/str(r),axis.checked_parent(root,r))[j]


def edges(s,n):
    return 81.5+s+89*np.arange(n+1)


def extract(root, home, steps):
    home.mkdir()
    for r,j,name in cases():
        folder = locate(root,r,j)
        inc = native.native(folder,r,"bottom-reference")["signals"][-1,:,0,0]
        meta,f = native.read(folder,native.key(r,"plus-half"))
        g = meta["config"]["geometry"]
        check((g["resolution"],g["vertical_center_shift_cells"])==(r,j/4),"placement")
        with np.load(f,allow_pickle=False) as raw:
            t = raw["time_um_c"]
            np.testing.assert_array_equal(raw.get("projection_wavelengths_um",arc.BASIS),arc.BASIS)
            v = raw["projections"][:,2,:,1].astype(float)
            for s in SHIFTS:
                for n in steps:
                    end = np.searchsorted(t,edges(s,n)[-1])
                    with (home/f"{name}-{s}-{n}.npz").open("xb") as stream:
                        np.savez(stream,t=t[:end],v=v[:end],inc=inc)


def packets(t,v,inc,s,n,tail=False):
    cut = edges(s,n)
    if not tail:
        check(t[-1]<cut[-1]<=t[-1]+t[0]+1e-10, "prefix length")
    else:
        check(t[-1]>=cut[-1],"missing final interval")
    starts=np.r_[0,np.searchsorted(t,cut if tail else cut[:-1])]
    check((np.diff(starts)>0).all(),"empty packet")
    out=np.empty((len(W),len(starts)),complex)
    # Evaluate each block in the five native bases, then mix in wavelength.
    for a,b in zip(starts,np.r_[starts[1:],len(t)],strict=True):
        i=np.searchsorted(arc.BASIS,W)
        f=(W-arc.BASIS[i-1])/(arc.BASIS[i]-arc.BASIS[i-1])
        z=np.exp(2j*np.pi*np.outer(1/W,t[a:b]))@v[a:b]
        k=np.arange(len(W))
        out[:,np.searchsorted(starts,a)]=t[0]*((1-f)*z[k,i-1]+f*z[k,i])/inc
    return out


def forecast(home,output,steps):
    output.mkdir()
    for _,_,name in cases():
        for n in steps:
            for s in SHIFTS:
                with np.load(home/f"{name}-{s}-{n}.npz",allow_pickle=False) as f:
                    data=packets(f["t"],f["v"],f["inc"],s,n)
                for order in (1,2):
                    pred,stats=zip(*(predict(row[1:],order,35-n) for row in data),strict=True)
                    z=np.column_stack((data,np.asarray(pred)))
                    diagnostics=np.array([[a,b,c,-1 if d is None else d,e] for a,b,c,d,e in stats])
                    with (output/f"{name}-{s}-{n}-{order}.npz").open("xb") as stream:
                        np.savez(stream,train=z,stats=diagnostics)
        print("Saved",name,flush=True)


def worst(error,good):
    if not np.any(good):
        return None
    k=int(np.argmax(np.where(good,abs(error),-1)))
    return [k,float(error[k])]


def compare(z,stats,actual,full,n):
    check(z.shape==(len(W),36) and np.isfinite(z).all(),"prediction")
    np.testing.assert_allclose(z[:,:n+1],actual[:,:n+1],rtol=0,atol=1e-11)
    y=z.sum(axis=1)
    x=full["s_native"][-1,:,2]
    power,phase=full["power_valid"][:,2],full["phase_valid"][:,2]
    floor=full["floor"][:,2]
    err=abs(y)**2-abs(x)**2
    phi=np.angle(y*x.conj())
    field=np.maximum(abs(actual[:,-1]),abs(z[:,n+1:]-actual[:,n+1:-1]).max(axis=1))
    a,b,c,d,ok=stats.T
    np.testing.assert_array_equal(ok,(a>=1e-6)&(b>0)&(c<1)&(d>=0)&(d<=1e-8))
    amp=abs(y)>floor
    flags=np.array([ok==1,field<=.005,abs(err)<=.02,amp&(abs(phi)<=.10)])
    masks=np.array([power|phase,power|phase,power,phase])
    miss=masks&~flags
    counts=[masks.sum(1).tolist(),miss.sum(1).tolist(),(~flags).sum(1).tolist()]
    joint=int(miss.any(0).sum())
    peaks=[]
    for lo,hi in native.INTERVALS:
        ix=np.flatnonzero((W>=lo)&(W<hi))
        p,q=(int(ix[np.argmax(abs(v[ix])**2)]) for v in (x,y))
        dw=1000*(W[q]-W[p])
        dp=abs(y[q])**2-abs(x[p])**2
        angle=np.angle(y[q]*x[p].conjugate())
        peaks.append([p,q,float(dw),float(dp),float(angle),bool(phase[p]),bool(amp[q])])
    return dict(counts=counts,joint=joint,peaks=peaks,
                maximum=[worst(err,power),worst(phi,phase),worst(field,power|phase),
                         worst(err,~power),worst(phi,~phase),worst(c,c>0)])


def review(root,forecasts,dest,steps):
    prior=axis.EV/"pair-turn01.json.gz"
    check(digest(prior)==PARENT,"prior")
    earlier=json.loads(gzip.decompress(prior.read_bytes()))["results"]
    # Bind the complete prediction set before inspecting any responses.
    files={p.name:digest(p) for p in sorted(forecasts.glob("*.npz"))}
    check(len(files)==36*len(steps),"missing forecasts")
    from scripts.pair_turn01 import TAIL
    source=axis.EV/"tail01.json.gz"
    check(digest(source)==TAIL,"partitions")
    blocks=json.loads(gzip.decompress(source.read_bytes()))["blocks"]
    cases_out={}
    for r,j,name in cases():
        folder=locate(root,r,j)
        source="ring-quarter01" if j==1 else "ring-grid-z-result"
        doc=axis.EV/(source+".json.gz")
        check(digest(doc)==PINS[source],"control")
        parent=json.loads(gzip.decompress(doc.read_bytes()))["meshes"][str(r)]
        obs=parent[("zero","quarter","half")[j]]["peaks"]
        if j!=2:
            for role in ("bottom-reference","top-reference","plus-half"):
                meta,_=native.read(folder,native.key(r,role))
                check(meta["arrays_sha256"]==parent["audit"]["timing"][role]["field_sha256"],"inputs")
        a,b=(native.straight(native.native(folder,r,role)) for role in ("bottom-reference","top-reference"))
        response=native.extract(native.native(folder,r,"plus-half"),a,b)
        full=response["s_native"][-1,:,2]
        assert_peaks=native.peaks(response)
        for x,y in zip(assert_peaks,obs,strict=True):
            check(x["wavelength_um"]==y["wavelength_um"] and x["qualified"]==y["qualified"]
                  and abs(x["drop_power"]-y["drop_power"])<=1e-10,"native peak")
        _,f=native.read(folder,native.key(r,"plus-half"))
        with np.load(f,allow_pickle=False) as src:
            t=src["time_um_c"]
            v=src["projections"][:,2,:,1].astype(float)
        result={}
        for shift,s in enumerate(SHIFTS):
            actual=packets(t,v,a["incident"][-1],s,35,True)
            np.testing.assert_allclose(actual.sum(axis=1),full,atol=1e-10,rtol=0)
            for i,p in enumerate(obs):
                idx=int(np.searchsorted(W,p["wavelength_um"]))
                ref=np.array([complex(*a) for a in blocks[name][shift][i]])
                np.testing.assert_allclose(actual[idx],ref,rtol=0,atol=1e-10)
            for n in steps:
                for order in (1,2):
                    key=f"{order}-{n}"
                    path=forecasts/f"{name}-{s}-{n}-{order}.npz"
                    check(digest(path)==files[path.name],"changed predictions")
                    with np.load(path,allow_pickle=False) as pred:
                        z=pred["train"]
                        record=compare(z,pred["stats"],actual,response,n)
                    for i,(peak,row) in enumerate(zip(record["peaks"],obs,strict=True)):
                        idx=peak[0]
                        check(W[idx]==row["wavelength_um"],"peak index")
                        y=z[idx].sum()
                        metrics=[max(abs(z[idx,n+1:]-actual[idx,n+1:-1])),
                                 abs(y)**2-abs(full[idx])**2,np.angle(y/full[idx])]
                        if n in STEPS:
                            old=earlier[key]["cases"][name][3*i+shift]
                            np.testing.assert_allclose(metrics,old[2:5],rtol=0,atol=1e-10)
                        peak.append(row["qualified"])
                    result.setdefault(key,[]).append(record)
        cases_out[name]=result
    report=dict(code=digest(__file__),plan=PLAN,parent=PARENT,forecasts=files,cases=cases_out)
    if steps==LONG:
        report["extension"]=EXTENT
    with dest.open("xb") as f:
        f.write(gzip.compress(json.dumps(report,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    for key in result:
        rows=[row for d in cases_out.values() for row in d[key]]
        print(key,np.array([row["counts"] for row in rows]).sum(axis=0).tolist(),
              sum(row["joint"] for row in rows))


def main():
    check(digest(axis.EV/"band-turn01.md")==PLAN and len(W)==1003,"protocol")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("extract","forecast","score"))
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("--forecasts",type=Path)
    p.add_argument("--long",action="store_true")
    a=p.parse_args()
    if a.long:
        check(digest(axis.EV/"extent-turn01.md")==EXTENT,"extension")
    steps=LONG if a.long else STEPS
    if a.stage=="extract":
        extract(a.source,a.destination,steps)
    elif a.stage=="forecast":
        forecast(a.source,a.destination,steps)
    else:
        review(a.source,a.forecasts,a.destination,steps)


if __name__=="__main__":
    main()
