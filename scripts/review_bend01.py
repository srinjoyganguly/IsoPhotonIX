"""Audit signed observations, local phase, independent flux and every raw mesh pair."""
import argparse
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scripts import bend01 as b, check_bend30_flux as mutual, clock_bend01 as clock

c,r,old = b.c,b.r,b.old
OUT = b.PLAN.with_name("circuit01.json.gz")
pairs = c.native.as_pairs


def parity(x):
    cross,bar = x[:,:2].T
    return np.stack((bar+cross,bar-cross))[:,None,:]


def compare(x,y):
    """Retain failures and test the mixed strong/weak gate a second way."""
    power = abs(abs(x)**2-abs(y)**2)
    error = abs(x-y)
    angle = abs(np.angle(x*np.conj(y)))
    strong = np.minimum(abs(x)**2,abs(y)**2)>.02
    ok = (power<=.035)&np.where(strong,(error<=.06)&(angle<=.12),error<=.04)
    if not np.isfinite([x,y]).all() or x.shape!=y.shape:
        raise ValueError("Invalid comparison")
    label = r.gates(x,y,True)
    if label!="".join("p" if v else "f" for v in ok.ravel()):
        raise ValueError("Inconsistent gates")
    return [label,int((power<=.035).sum()),float(power.max()),float(error.max()),
            float(angle[strong].max()) if strong.any() else None]


def changes(x,y,u,v):
    """Compare old-to-new power and phase changes from MPB and mutual flux."""
    p = abs(abs(y)**2-abs(x)**2-abs(v)**2+abs(u)**2)
    h = abs(np.angle(y*x.conj()*u*v.conj()))
    valid = np.min(abs(np.stack([x,y,u,v]))**2,axis=0)>.02
    if not np.isfinite([p,h]).all():
        raise ValueError("Invalid flux")
    return [int((p<=.035).sum()),float(p.max()),int(valid.sum()),
            int((h[valid]<=.12).sum()),float(h[valid].max()) if valid.any() else None]


def segment_prediction(base,L,beta,lead):
    change = np.zeros((len(old.L),2,1,3))
    change[old.L==.75] = (2-L)*lead/2
    change[old.L==2.] = (L-2)*beta.T[:,None,:]
    expected = base*np.exp(1j*change)
    np.testing.assert_allclose(np.prod(np.exp(1j*change[:5]),axis=0),
        np.exp(1j*(L-2)*(beta.T[:,None,:]-lead)),atol=1e-13,rtol=0)
    return expected


def native(mp,m,L):
    s,mon,folder,key,ref,cfg = b.build(mp,m,L)
    folder,key = clock.identify(folder,key)
    stage = r.stage(folder,key)
    limit = clock.check(folder,key)
    def project(i,sign):
        np.testing.assert_allclose(mp.get_flux_freqs(mon[i]),cfg["frequency_per_um"],atol=2e-15,rtol=0)
        amp = c.native.project(mp,s,mon[i],cfg["ports"][i],cfg,sign,m)[0]
        x = s.get_flux_data(mon[i])
        flux = r.signed(x.E,x.H)
        np.testing.assert_allclose(flux,mp.get_fluxes(mon[i]),atol=1e-11,rtol=0)
        return amp,flux*sign
    incident = b.incident(ref,m)
    s.load_flux_data(mon[3],incident)
    inc,flux = project(3,-1)
    if min(flux)<=0 or min(abs(inc)**2)<max(abs(inc)**2)*1e-6:
        raise ValueError("Dark reference")
    if m<24:
        with np.load(ref) as f:
            np.testing.assert_allclose(inc,f["incident"],atol=1e-8,rtol=0)
    raw = folder/"fields.npz"
    with np.load(raw) as a:
        if len(a.files)!=52 or not all(np.isfinite(q).all() for q in a.values()):
            raise ValueError("Monitor data")
        c.restore(s,mon,a)
    y = [project(i,-port["inward_sign"]) for i,port in enumerate(cfg["ports"])]
    out,power = map(np.array,zip(*y))
    patch = np.array([[[s.get_dft_array(mon[p],h,i).mean() for i in range(3)]
                 for h in (mp.Ey,mp.Hz)] for p in range(10,32)])
    s.reset_meep()
    result = (out/inc).T
    envelope = np.stack([v.reshape(-1,3) for v in (incident.E,incident.H)])
    def independent(path):
        with np.load(path) as a:
            return np.stack([mutual.project(np.stack([a[k+str(i)].reshape(-1,3)
                            for k in "EH"]),envelope)[0] for i in (0,1)],axis=1)
    controls = independent(b.sources(m)[-1]),independent(raw)
    row = dict(stage=stage,raw=c.sha(raw),limit=limit,clock=c.sha(folder/"ports.json"),replayed=key["earlier"],s=pairs(result),aperture=(power/flux).T.tolist())
    return row,result,patch,controls


def trial(mp,m,L):
    col,beta,lead = b.rates(m)
    if m<28:
        t,prior = old.trial(m,mp,np.asarray(c.model()["frequency_per_um"]))
        if not t["passed"] or t!=r.packet("circuit-bend30-cuts")["meshes"][str(m)]:
            raise ValueError("Original patch receipt")
    row,out,patch,control = native(mp,m,L)
    primary,split = b.transfer(col[:,:2],2*(L-2)*(beta-lead[:,None]))
    p = parity(out)
    if np.min(abs(p)**2)<=.02:
        raise ValueError("Dark output parity")
    local,minimum,observed = old.samples(patch,p)
    detail = dict(patch=pairs(patch),mutual=[pairs(v) for v in control])
    if m<28:
        expected = segment_prediction(prior[2][0],L,beta,lead)
        delta = np.angle(expected/observed[0])
        double = np.prod(expected[:5],axis=0)**2/p
        local.update(segment=old.summary(delta),double=old.summary(np.angle(double)))
        detail.update(delta=delta.tolist(),double=pairs(double))
    scores = [compare(x,out[:,:2]) for x in (primary,split,col[:,:2])]
    local["parity"] = old.summary(np.angle(parity(primary)/p))
    row.update(scores=scores,minimum=minimum,local=local,
               flux=changes(col[:,:2],out[:,:2],*control))
    return row,detail


def single(mp,m,L,write=False):
    folder = b.ROOT/"exact"/f"{m}-{L}"
    row,detail = trial(mp,m,L)
    data = r.b.encoded(dict(details=detail,row=row,review=c.sha(Path(__file__))))
    path = folder/"review.json.gz"
    if write:
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes()!=data:
        raise ValueError(path)
    print(m,L,row["scores"],row["flux"],row["local"],flush=True)


def report(meshes):
    if b.prediction()!=b.FORECAST.read_bytes():
        raise ValueError("Forecast")
    rows,raw,double = {},{},{}
    for L in (1,3):
        cols,ratios = {},{}
        for m in meshes:
            key = f"{m}-{L}"
            folder = b.ROOT/"exact"/key
            data = (folder/"review.json.gz").read_bytes()
            a = json.loads(gzip.decompress(data))
            row = a["row"]
            if (a["review"]!=c.sha(Path(__file__)) or c.sha(folder/"stage.json")!=row["stage"][0]
                    or c.sha(folder/"fields.npz")!=row["raw"] or c.sha(folder/"ports.json")!=row["clock"]
                    or clock.check(folder,c.read(folder/"stage.json")["key"])!=row["limit"]):
                raise ValueError(folder)
            rows[key] = dict(row,archive=sha256(data).hexdigest())
            cols[m] = r.column(row["s"])
            if m<28:
                ratios[m] = np.asarray(a["details"]["double"])@[1,1j]
        for i,j in combinations(meshes,2):
            key = f"{i}/{j}-{L}"
            x,y = cols[i],cols[j]
            raw[key] = [compare(x,y),compare(x[:,:2],y[:,:2])]
            if j<28:
                double[key] = old.summary(np.angle(ratios[j]/ratios[i]))
    return dict(plan=b.PIN,prediction=c.sha(b.FORECAST),review=c.sha(Path(__file__)),
        order="Mesh-L in um. Stage receipt, steps, peak KiB, wall s, resumes. "
              "Frequency then cross/bar/lower return/upper return. Scores primary, "
              "split only, unchanged. Raw all ports then through. Gates p/f, power "
              "count, worst power, complex and strong phase rad. Flux change agreement "
              "power count and max, strong count, phase count and max rad. "
              "Local rows as circuit-bend30-cuts, segment (10,2,2,3).",
        rows=rows,raw=raw,double=double)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("acquire","replay","write","check"))
    p.add_argument("case",nargs="*",type=int)
    a = p.parse_args()
    if a.mode in ("acquire","replay"):
        mp = c.solver()
        mp.verbosity(0)
        single(mp,*a.case,write=a.mode=="acquire")
    else:
        data = r.b.encoded(report(b.MESHES))
        if a.mode=="write":
            with OUT.open("xb") as f:
                f.write(data)
        if OUT.read_bytes()!=data:
            raise ValueError("Receipt changed")
        print(c.sha(OUT))
