"""Forecast doubled ring measurements without opening their native arrays during fitting."""
import argparse
import gzip
import io
import json
from pathlib import Path

import numpy as np

from scripts import band_turn01 as band
from scripts.band_turn01 import W, native, axis, check, digest, predict

PLAN="8a6f0aa6105a6c14f314565785ee8dbed518bc17f15b455b294b83cfe4551c31"
SHORT="ee0cc49d026bd8e53d80cad0086c331703a3818ca71a58108408e81f9196a97d"
LONG="d6ceb8e408cf6627b9c6060423bc24e3ed524295733058dea01b8f1fd3f8d17f"


def inputs(data,scale):
    folder=axis.checked_parent(data,24) if scale==1 else data/"ring-matched-r24-duration"
    if scale==2:
        pins=["5b16600288d69b2b24b2245a0fc53acd9e0be17366cea1a780e399c75355661e",
              "f7444df1a0d246bd48454582b27950e5c95f0c75c8c929cf52360d7a70694dfe",
              "0ab59b4f09a13b85647cd64244c0b8cd0335d14ca030cc3f07d9108c78a9f0a2"]
        for name,pin in zip(("bottom-reference-t1","top-reference-t1","plus-half-t2"),pins,strict=True):
            check(digest(folder/f"r24-{name}.json")==pin,"long input")
    a=native.native(folder,24,"bottom-reference")
    m,f=native.read(folder,native.key(24,"plus-half",scale))
    check(m["config"]["duration_um_c"]==3200*scale and m["source_and_offsets_sha256"]==
          a["receipt"]["source_and_offsets_sha256"],"clock or source")
    with np.load(f,allow_pickle=False) as raw:
        return folder,a,raw["time_um_c"],raw["projections"][:,2,:,1].astype(float)


def forecast(data,folder):
    prior=axis.EV/"extent-turn01.json.gz"
    check(digest(prior)==SHORT,"earlier forecast")
    held=json.loads(gzip.decompress(prior.read_bytes()))["forecasts"]
    _,a,t,v=inputs(data,1)
    folder.mkdir()
    for s in band.SHIFTS:
        for n in band.LONG:
            end=np.searchsorted(t,band.edges(s,n)[-1])
            z=band.packets(t[:end],v[:end],a["signals"][-1,:,0,0],s,n)
            for m in (1,2):
                file=f"24-2-{s}-{n}-{m}.npz"
                def solve(total):
                    f,d=zip(*(predict(row[1:],m,total-n) for row in z),strict=True)
                    return np.column_stack((z,np.asarray(f))),np.array([
                        [a,b,c,-1 if r is None else r,ok] for a,b,c,r,ok in d])
                short,stats=solve(35)
                b=io.BytesIO()
                np.savez(b,train=short,stats=stats)
                import hashlib
                check(hashlib.sha256(b.getvalue()).hexdigest()==held[file],"earlier train")
                extended,stats=solve(71)
                np.testing.assert_allclose(extended[:,:36],short,rtol=0,atol=1e-11)
                with (folder/file).open("xb") as stream:
                    np.savez(stream,train=extended,stats=stats)


def actual(t,v,inc,s):
    # Cumulative integral at all observed block boundaries including truncated final block.
    idx=np.searchsorted(t,band.edges(s,71))
    check(idx[-2]<idx[-1] and len(t)-idx[-1]<=6,"duration")
    basis=band.arc.BASIS
    blocks=[]
    for w,b in zip(W,inc,strict=True):
        i=np.searchsorted(basis,w)
        h=(w-basis[i-1])/(basis[i]-basis[i-1])
        samples=((1-h)*v[:,i-1]+h*v[:,i])*np.exp(2j*np.pi*t/w)
        partial=np.r_[0j,np.cumsum(samples)]
        blocks.append(t[0]*np.diff(partial[np.r_[0,idx,len(t)]])/b)
    return np.array(blocks)


def score(y,stats,blocks,n,truth):
    total=y.sum(1)
    z=truth["s_native"][-1,:,2]
    field=abs(np.column_stack((y,np.zeros(len(W))))-blocks)
    check(np.max(abs(blocks.sum(1)-z))<1e-10,"time integral")
    p=truth["power_valid"][:,2]
    h=truth["phase_valid"][:,2]
    floor=truth["floor"][:,2]
    power=abs(total)**2-abs(z)**2
    phase=np.angle(total*z.conj())
    worst=field[:,n+1:].max(1)
    tests=np.array([stats[:,-1]!=1,worst>.005,abs(power)>.02,(abs(phase)>.10)|(abs(total)<=floor)])
    eligible=np.array([p|h,p|h,p,h])
    hits=eligible&tests
    peaks=[]
    for region,peak in zip(native.INTERVALS,native.peaks(truth),strict=True):
        ix=np.flatnonzero((W>=region[0])&(W<region[1]))
        i,j=[int(ix[np.argmax(abs(a[ix])**2)]) for a in (z,total)]
        peaks.append([1000*(W[j]-W[i]),abs(total[j])**2-abs(z[i])**2,np.angle(total[j]/z[i]),
                      bool(peak["qualified"]),bool(h[i]),bool(abs(total[j])>floor[j])])
    six=[]
    for wave in (1.5253,1.5254,1.5255,1.5517,1.579,native.EXACT_ANSYS):
        k=int(np.argmin(abs(W-wave)))
        check(abs(W[k]-wave)<1e-13,"old target")
        six.append(abs(total[k]-z[k]))
    return dict(eligible=eligible.sum(1).tolist(),miss=hits.sum(1).tolist(),raw=tests.sum(1).tolist(),
                joint=int(hits.any(0).sum()),peaks=peaks,six=six,max_root=float(stats[:,2].max()),
                maxima=[band.worst(u,mask) for u,mask in ((worst,p|h),(power,p),(phase,h))])


def review(data,folder,out):
    files={p.name:digest(p) for p in sorted(folder.glob("*.npz"))}
    check(len(files)==18,"forecast set")
    loc,a,t,v=inputs(data,2)
    doc=loc/"native-result.json"
    check(digest(doc)==LONG,"long control")
    truth=native.extract(native.native(loc,24,"plus-half",2),native.straight(a),
                         native.straight(native.native(loc,24,"top-reference")))
    for x,y in zip(native.peaks(truth),json.loads(doc.read_bytes())["native_peaks"],strict=True):
        check(x["qualified"]==y["qualified"] and x["wavelength_um"]==y["wavelength_um"]
              and abs(x["drop_power"]-y["drop_power"])<=1e-10,"target")
    cases={}
    for s in band.SHIFTS:
        blocks=actual(t,v,a["signals"][-1,:,0,0],s)
        for n in band.LONG:
            for m in (1,2):
                f=folder/f"24-2-{s}-{n}-{m}.npz"
                check(digest(f)==files[f.name],"prediction changed")
                with np.load(f,allow_pickle=False) as r:
                    item=score(r["train"],r["stats"],blocks,n,truth)
                cases.setdefault(f"{m}-{n}",[]).append(item)
    report=dict(plan=PLAN,prior=SHORT,control=LONG,code=digest(__file__),files=files,cases=cases)
    with out.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(report,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    for label,rows in cases.items():
        print(label,np.sum([t["miss"] for t in rows],axis=0),max(max(t["six"]) for t in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--score",type=Path)
    a=p.parse_args()
    check(digest(axis.EV/"late-turn01.md")==PLAN,"plan")
    if a.score is None:
        forecast(a.data,a.folder)
    else:
        review(a.data,a.folder,a.score)
