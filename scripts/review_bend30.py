"""Review modal and total aperture power in the same direction and units."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scripts import bend30_clock as c, bend30_bands as b, bend30_device as d
from scripts.review_bend_opposite import gates, column, packet


def signed(e,h):
    if not (e.shape==h.shape and np.iscomplexobj(e) and np.iscomplexobj(h)
            and np.isfinite(e).all() and np.isfinite(h).all()):
        raise ValueError("Invalid monitor")
    return (e*h.conj()).real.reshape(-1,3).sum(axis=0)


def stage(folder,key):
    report=folder/"stage.json"
    r=c.read(report)
    y=r["stage"]
    if (r["key"]!=key or c.sha(folder/"fields.npz")!=r["raw"] or len(r["cpu"])!=1
            or not c.parent.settled(y,key["mesh"]) or y["energy_limit"]!=1e-4
            or y["complex_monitor_increment_limit"]!=.002 or y["consecutive_required"]!=2
            or any(t!=i*8 for i,(t,_,_) in enumerate(y["history"],1))):
        raise ValueError(report)
    return [c.sha(report),y["steps"],r["peak"],sum(t[-1] for t in y["series"])+y["tail"],y["resumes"]]


def load_mask(mp,m):
    # Same pre-init tensor import as the two original right-upper launches.
    path=c.ROOT/f"mask{m}"
    class Replay:
        def __getattr__(self,k):
            return getattr(mp,k)
        def Simulation(self,**kw):
            kw["geometry"]=[]
            s=mp.Simulation(**kw)
            s.load(str(path),load_fields=False)
            return s
    return Replay()


def replay(mp,m,model):
    s,mon=c.native.build_simulation(load_mask(mp,m),model,3,m,False)
    d.verify(s,c.ROOT/f"mask{m}",d.material(m)[0]["checks"],mp)
    return s,mon


def measure(mp,m):
    key=c.key(mp,m)
    ref,dev=[c.ROOT/f"{k}{m}" for k in ("ref","device")]
    a=stage(ref,key)
    limit=d.incident_bound(ref,c.read(ref/"stage.json")["stage"])
    key.update(masks=[d.material(n)[1] for n in (16,20,24,28)],prediction=c.sha(b.PRED),reference=a[0])
    v=stage(dev,key)
    model=c.model()
    s,mon=replay(mp,m,model)
    def project(i,sign):
        np.testing.assert_allclose(mp.get_flux_freqs(mon[i]),model["frequency_per_um"],rtol=0,atol=2e-15)
        amp,*_=c.native.project(mp,s,mon[i],model["ports"][i],model,sign,m)
        x=s.get_flux_data(mon[i])
        power=signed(x.E,x.H)
        np.testing.assert_allclose(power,mp.get_fluxes(mon[i]),atol=1e-11,rtol=0)
        return amp,power*sign
    with np.load(ref/"fields.npz") as raw:
        c.restore(s,{i:mon[i] for i in (3,1)},raw)
    inc,flux=project(3,-1)
    through=project(1,-1)[0]/inc
    if min(flux)<=0 or min(abs(inc)**2)<max(abs(inc)**2)*1e-6 or min(abs(through)**2)<=.02:
        raise ValueError("Unusable reference")
    with np.load(dev/"fields.npz") as raw:
        c.restore(s,mon,raw)
    p=[project(i,-port["inward_sign"]) for i,port in enumerate(model["ports"])]
    out,power=map(np.array,zip(*p))
    s.reset_meep()
    pairs=c.native.as_pairs
    return dict(reference=a,incident_bound=limit,device=v,s=pairs((out/inc).T),H=pairs(through),aperture=(power/flux).T.tolist())


def compare(predicted,observed):
    errors=np.array(predicted["power"])-abs(observed)**2
    shift=np.array(predicted["theta"])-b.theta(observed)
    delta=.5*np.angle(np.exp(2j*shift))
    return [int(np.sum(abs(errors)<=.035)),float(np.max(abs(errors))),
            int(np.sum(abs(delta)<=.12)),float(np.max(abs(delta)))]


def report():
    model=b.forecast()
    if b.PRED.read_bytes()!=b.encoded(model):
        raise ValueError("Changed predictions")
    mp=c.solver()
    mp.verbosity(0)
    stages={str(k):measure(mp,k) for k in (24,28)}
    prior=packet("circuit-bend-opposite")
    cols={k:column(r["s"]) for k,r in {**{i:prior[i] for i in ("16","20")},**stages}.items()}
    cross={}
    for x,y in combinations(cols,2):
        u,v=cols[x],cols[y]
        power=abs(u[:,:2])**2-abs(v[:,:2])**2
        cross[x+"/"+y]=[gates(u,v,True),int(np.sum(abs(power)<=.035)),float(np.max(abs(power)))]
    return dict(prediction=c.sha(b.PRED),review=c.sha(Path(__file__)),worker=c.sha(Path(d.__file__)),
        order="frequency then LL LU RL RU. Stage receipt, steps, peak KiB, interval wall s, restarts. "
              "Mesh gates, transmitted power pass count and max error. Models as forecast, "
              "power count/max then half phase count/max rad.",
        stages=stages,mesh=cross,
        models={k:[compare(p,cols[k][:,:2]) for p in r] for k,r in model["models"].items()})


if __name__=="__main__":
    if sys.argv[1]=="acquire":
        m=int(sys.argv[2])
        mp=c.solver()
        mp.verbosity(0)
        d.device(load_mask(mp,m),m)
    else:
        data=b.encoded(report())
        with Path(sys.argv[1]).open("xb") as f:
            f.write(data)
