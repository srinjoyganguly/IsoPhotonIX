"""Bound a scalar correction and separate the signed residual from its mixed term."""
import json
from pathlib import Path

import numpy as np

from scripts import review_ring_seam as r

PLAN = r.run.PLAN.with_name("ring-seam-residual-protocol.json")
SOURCE = PLAN.with_name("ring-seam.json.gz")
folder = Path("datasets/ring-seam")


def metrics(o,s,m,weights=None):
    def sum_pixels(a):
        b = a.reshape(len(a),-1).sum(1)
        return b if weights is None else weights@b
    def product(a,b):
        return sum_pixels(a.conj()*b)
    def inner(a,b):
        return sum(.5*product(x,y)/product(z,z).real for x,y,z in
                   zip(*(np.split(v,2,axis=1) for v in (a,b,s)),strict=True))
    def flux(x,y):
        value = product(y[:,3],x[:,0])-product(y[:,2],x[:,1])
        return value.real*(1 if weights is not None else .5)/m**2
    norm = inner(o,o).real
    linked = inner(o,s)
    gain = linked/norm
    residual = np.maximum(0,1-abs(linked)**2/norm)
    phase = np.maximum(0,1+norm-2*abs(linked))
    if weights is None:
        # Direct projection and orthogonality verify the optimistic bound.
        d = s-gain[:,None,None,None]*o
        np.testing.assert_allclose(inner(o,d),0,atol=1e-12)
        np.testing.assert_allclose(inner(d,d),residual,atol=1e-12)
    else:
        phase = inner(s-o,s-o).real
    delta = s-o
    self_term = flux(delta,delta)
    mixed = flux(o,delta)+flux(delta,o)
    current = flux(s,s)
    previous = flux(o,o)
    r.close(self_term+mixed,current-previous)
    result = np.stack([np.sqrt(residual),np.sqrt(phase),gain.real,gain.imag,
                       self_term/abs(current),mixed/abs(current),previous,current],axis=1)
    r.require(np.isfinite(result).all(),"Missing denominator")
    return result


def replay(case,prior,closed):
    _,ref,fields = r.capture(folder.resolve(),case,closed)
    t = ref["time_um_c"]
    fit = r.old.fit
    phases = np.stack([fit.window(t,case["centre_um_c"]+d,h,w) for w in fit.WAVES for h,d in r.old.windows])
    weights = abs(phases[:18])**2/(t[1]-t[0])
    phases /= np.repeat([complex(*a) for a in case["incident_ri"]],18)[:,None]
    def cut(i,u,v):
        f,o,s = [a[:,i,:,u,v].astype(float) for a in fields]
        o -= f
        s -= f
        def project(a):
            return r.old.box.transform(phases,a[:,None])[:,0]
        return np.vstack([metrics(project(o),project(s),case["mesh"]),metrics(o,s,case["mesh"],weights)])
    c = [slice(*q) for q in case["crop"]]
    data = np.array([[cut(i,*c),cut(i,slice(None),slice(None))] for i in range(7)])
    r.close(data[:,:,:,6:],np.asarray(prior)[:,:,:,2:])
    return data


def summarize(x,mask):
    a = x[:,:,mask]
    v,u = a[:,:,:,4],a[:,:,:,5]
    return dict(n=int(mask.sum()),pass_gain=(a[:,:,:,0]<=.15).sum(2).tolist(),
                pass_unit=(a[:,:,:,1]<=.15).sum(2).tolist(),negative=(v<0).sum(2).tolist(),
                mixed=((abs(u)>abs(v))&(u*(u+v)>0)).sum(2).tolist(),
                tangent_range=np.array([a[3,:,:,0].min(1),a[3,:,:,0].max(1)]).tolist())


def main():
    source = r.old.load(SOURCE)
    parent = folder/"full.json.gz"
    r.require(r.sha(SOURCE)==json.loads(PLAN.read_bytes())["source"] and source["script"]==r.sha(r.__file__)
              and source["full"]==r.sha(parent),"Changed parent")
    rows,full = [],[]
    for case,record,old,closed in zip(r.old.load(r.old.box.OUTPUT)["records"],source["records"],
                                      r.old.load(parent),r.old.load(r.SINGLE)["stages"],strict=True):
        values = replay(case,old,closed)
        full.append(values.tolist())
        mask = np.array(list(record["status"]+record["status"][:18]))!="-"
        record_now = dict(mesh=case["mesh"])
        for key,select in [("primary",mask),("isolated",mask & np.tile(record["isolated"],3))]:
            record_now[key] = [summarize(values,select & b) for b in (np.arange(54)<36,np.arange(54)>=36)]
        print(case["mesh"],record_now["primary"][0],flush=True)
        rows.append(record_now)
    path = folder/"residual.json.gz"
    r.old.write(path,full)
    r.old.write(PLAN.with_name("ring-seam-residual.json.gz"),
                dict(protocol=r.sha(PLAN),script=r.sha(__file__),raw=r.sha(path),records=rows,
                     counts="Spectrum, pulse. Rows by increasing y, narrow then wide. Unit for pulses uses unchanged fields.",
                     full="mesh/y/aperture/window, best and unit rms, gain real and imag, D and mixed over abs(S flux), O and S flux."))


if __name__=="__main__":
    main()
