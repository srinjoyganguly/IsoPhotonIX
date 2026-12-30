"""Run or review the predeclared paired z translation. Preserve raw failures."""
from pathlib import Path
import sys

import numpy as np
from scripts import bend30_zbands as rates, bend30_zmask as masks, review_bend30 as r

z,c,b=rates.z,rates.c,rates.b


def identity(mp,q):
    key=z.key(mp,q)
    ref=z.ROOT/f"ref{q}"
    stage=r.stage(ref,key)
    limit=r.d.incident_bound(ref,c.read(ref/"stage.json")["stage"])
    key.update(reference=stage[0],prediction=c.sha(rates.PRED),mask=masks.material(mp,q)[1],
               review=c.sha(Path(__file__)))
    return key,stage,limit


def device(mp,q):
    from meep.simulation import FluxData
    if b.encoded(rates.forecast())!=rates.PRED.read_bytes():
        raise ValueError("Changed prediction")
    key,_,limit=identity(mp,q)
    print("Incident-only increment bound",limit,flush=True)
    folder=z.ROOT/f"device{q}"
    folder.mkdir(exist_ok=True)
    s,mon=masks.load(mp,q)
    with np.load(z.ROOT/f"ref{q}/fields.npz") as f:
        s.load_minus_flux_data(mon[3],FluxData(E=f["E3"],H=f["H3"]))
    c.save(s,mon,folder,key)
    s.reset_meep()


def measure(mp,q):
    key,ref,bound=identity(mp,q)
    folder=z.ROOT/f"device{q}"
    stage=r.stage(folder,key)
    s,mon=masks.load(mp,q)
    model=z.model(q)
    def project(i,sign):
        np.testing.assert_allclose(mp.get_flux_freqs(mon[i]),model["frequency_per_um"],atol=2e-15,rtol=0)
        alpha=z.project(mp,s,mon[i],i,q,sign)
        fields=s.get_flux_data(mon[i])
        power=r.signed(fields.E,fields.H)
        np.testing.assert_allclose(power,mp.get_fluxes(mon[i]),atol=1e-11,rtol=0)
        if not np.isfinite(alpha).all() or not np.isfinite(power).all():
            raise ValueError("Invalid port")
        return alpha,sign*power
    with np.load(z.ROOT/f"ref{q}/fields.npz") as raw:
        c.restore(s,{i:mon[i] for i in (3,1)},raw)
    inc,flux=project(3,-1)
    if min(flux)<=0 or min(abs(inc)**2)<max(abs(inc)**2)*1e-6:
        raise ValueError("Reference")
    through=project(1,-1)[0]/inc
    with np.load(folder/"fields.npz") as raw:
        c.restore(s,mon,raw)
    outputs=[project(i,-port["inward_sign"]) for i,port in enumerate(model["ports"])]
    out,power=map(np.array,zip(*outputs))
    s.reset_meep()
    return dict(q=q,reference=ref,device=stage,incident_bound=bound,H=c.native.as_pairs(through),
                s=c.native.as_pairs((out/inc).T),aperture=(power/flux).T.tolist())


def paired(models,x,y):
    difference=np.diff([p["power"] for p in models],axis=0)[0]
    power=difference-(abs(y)**2-abs(x)**2)
    t=np.diff([p["theta"] for p in models],axis=0)[0]
    angle=.5*np.angle(np.exp(2j*(t-b.theta(y)+b.theta(x))))
    return dict(error=power.tolist(),angle=angle.tolist(),count=int(np.sum(abs(power)<=.035)),
                phase_count=int(np.sum(abs(angle)<=.12)))


def report(mp):
    forecast=rates.forecast()
    if b.encoded(forecast)!=rates.PRED.read_bytes():
        raise ValueError("Changed predictions")
    baseline=c.read(c.ROOT/"control24.json")
    original=b.column(baseline["s"])
    stages=[measure(mp,q) for q in range(2)]
    x,y=[b.column(row["s"]) for row in stages]
    h=np.array([row["H"] for row in stages])@[1.,1j]
    delta=abs(h)**2-1
    h_ok=max(abs(delta).max(),abs(delta[0]-delta[1]).max())<=.035
    control=r.gates(original,x,True)
    comparison=[r.gates(original,y,True),r.gates(x,y,True)]
    models=[]
    if all(a["eligible"] for a in forecast["cases"]):
        for m in zip(*(a["models"] for a in forecast["cases"]),strict=True):
            left,right=[r.compare(p,v[:,:2]) for p,v in zip(m,(x,y))]
            pair=paired(m,x[:,:2],y[:,:2])
            ok=all(n==6 and j==3 for n,_,j,_ in (left,right)) and pair["count"]==6 and pair["phase_count"]==3
            models.append(dict(centred=left,translated=right,paired=pair,met=ok))
    qualified=bool(h_ok and control=="p"*12 and models)
    return dict(order="Original-centred, then original-translated and centred-translated. "
                 "Raw gates by frequency then LL LU RL RU. Same model order as forecast. "
                 "Counts/max for power then phase. Pair = predicted minus observed change.",
        plan=c.sha(z.PLAN),predictions=c.sha(rates.PRED),worker=c.sha(Path(__file__)),stages=stages,
        control=control,comparisons=comparison,H_power_error=delta.tolist(),H_ok=bool(h_ok),
        models=models,controls_valid=qualified,scaled_pass=bool(qualified and models[0]["met"]))


if __name__=="__main__":
    mp=c.solver()
    mp.verbosity(0)
    if sys.argv[1]=="device":
        device(mp,int(sys.argv[2]))
    else:
        payload=b.encoded(report(mp))
        with Path(sys.argv[1]).open("xb") as f:
            f.write(payload)
