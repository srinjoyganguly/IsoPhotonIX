"""Cross-validate central complex ring poles, residues and phase after omitting observation channels."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.joint_ring_poles import FC, envelope
from scripts.loaded_ring_x_registration import ROOT, digest, key, read

NAMES=("Hz0","Hz1","Hz2","through","drop")
POLICY=ROOT/"docs/verification/ring-long-pole-identification-protocol.json"
GROUPS={"all":list(range(5)),**{"omit-"+name:[i for i in range(5) if i!=j] for j,name in enumerate(NAMES)},
        "internal-only":[0,1,2],"ports-only":[3,4]}
WINDOWS=((350,1800),(600,2400),(1100,3100),(1600,4000))


def physical(file):
    from scripts.qualify_loaded_ring_poles import read_signals
    data=read_signals(file)
    with np.load(file,allow_pickle=False) as a:
        idx=int(np.flatnonzero(np.isclose(data["basis"],1.55,atol=1e-12,rtol=0))[0])
        signals=np.column_stack((a["ring_Hz"],a["projections"][:,1,idx,0],a["projections"][:,2,idx,1]))
        return data["t"],signals,a["probe_xyz_grid"]


def fit(t,z,group,indices,start,stop,depth,ranks,peak,width):
    train=(t>=start)&(t<=stop);late=(t>=4750)&(t<=5750)
    y=z[train];norm=np.sqrt(np.mean(abs(y)**2,axis=0))
    if np.any(norm<=0):raise ValueError("A training observer has zero field.")
    normalized=y/norm;sub=normalized[:,indices]
    c=len(indices);count=len(y)-depth
    if count<=max(ranks):raise ValueError("Insufficient samples for the requested causal model.")
    hankel=np.stack([sub[i:i+count].T for i in range(depth+1)]).reshape((depth+1)*c,count)
    a,b=hankel[:-c],hankel[c:]
    u,s,vh=np.linalg.svd(a,full_matrices=False)
    period=t[1]-t[0];t0=t[train][0]
    target=np.rint((t[late]-t0)/period).astype(int);truth=z[late]/norm
    rows=[]
    for rank in ranks:
        basis=(u[:,:rank].conj().T@b@vh[:rank].conj().T)/s[None,:rank]
        logs=np.log(np.linalg.eigvals(basis).astype(complex))
        amplitudes=np.linalg.lstsq(np.exp(np.arange(len(y))[:,None]*logs),normalized,rcond=1e-12)[0]
        with np.errstate(over="ignore",invalid="ignore"):
            pred=np.exp(target[:,None]*logs)@amplitudes;err=pred-truth
            by=np.linalg.norm(err,axis=0)/np.linalg.norm(truth,axis=0);joint=np.linalg.norm(err)/np.linalg.norm(truth)
        accepted=bool(np.isfinite(joint) and joint<=.15 and np.all(by<=.25))
        poles=[]
        for p,amp in zip(logs,amplitudes):
            freq=FC-p.imag/(2*np.pi*period);decay=-p.real/period
            if freq<=0 or decay<=0:continue
            wavelength=1000/freq;q=np.pi*freq/decay
            if abs(wavelength-peak)>width or not 50<=q<=20000 or np.sum(abs(amp)>=.02)<2:continue
            anchored=amp*np.exp((1700-t0)*p/period)
            resolved=abs(anchored)>=.1*max(abs(anchored))
            phases=[float(np.angle(a*anchored[-1].conj())) if keep and resolved[-1] else None
                    for a,keep in zip(anchored,resolved)]
            poles.append(dict(nm=float(wavelength),q=float(q),phase_relative_to_drop_rad=phases,
                              normalized_anchor_magnitudes=abs(anchored).tolist()))
        rows.append(dict(group=group,train=[start,stop],depth=depth,rank=rank,joint=float(joint) if np.isfinite(joint) else None,
                   per_channel=[float(x) if np.isfinite(x) else None for x in by],forecast_pass=accepted,
                   central_poles=sorted(poles,key=lambda r:r["nm"])))
    return rows


def control(num):
    t=np.arange(0,6402,.2)
    rng=np.random.default_rng(93778)
    w=[1551.38,1552.08][:num]+[1541.4,1560.3]
    q=[1100.,1180.][:num]+[1160.,750.]
    residues=rng.uniform(.5,1.5,(len(w),5))*np.exp(1j*rng.uniform(-np.pi,np.pi,(len(w),5)))
    signals=sum(np.real(np.exp((-(np.pi*1000/lam)/qual-2j*np.pi*1000/lam)*t)[:,None]*r)
                for lam,qual,r in zip(w,q,residues))
    tt,z,_=envelope(t,signals)
    cases=[]
    for group in ("all","omit-drop","omit-through","internal-only","ports-only"):
        model=fit(tt,z,group,GROUPS[group],600,2400,48,[len(w)],1551.75,1.6184)[0]
        poles=model["central_poles"];errs=[]
        for j,p in enumerate(poles[:num]):
            expected=np.angle(residues[j]*residues[j,-1].conj())
            found=p["phase_relative_to_drop_rad"]
            use=np.array([v is not None for v in found])
            phase=float(np.max(abs(np.angle(np.exp(1j*(np.asarray([v for v in found if v is not None])-expected[use])))))) if use.any() else None
            errs.append(dict(error_nm=abs(p["nm"]-w[j]),relative_q=abs(p["q"]/q[j]-1),maximum_signed_phase_rad=phase))
        cases.append(dict(group=group,found=len(poles),errors=errs,forecast_pass=model["forecast_pass"],
              passed=len(poles)==num and model["forecast_pass"] and all(e["error_nm"]<=.02 and e["relative_q"]<=.05 and
                         e["maximum_signed_phase_rad"] is not None and e["maximum_signed_phase_rad"]<=.1 for e in errs)))
    return dict(known_central_modes=num,cases=cases,passed=all(c["passed"] for c in cases))


def arc(phases):
    if any(p is None for p in phases) or not phases:return None
    z=np.exp(1j*np.asarray(phases))
    return float(np.max(abs(np.angle(z[:,None]*z[None,:].conj()))))


def run(data,physical_report,archive):
    j=json.loads(physical_report.read_bytes());c=j["temporal_pole_check"]["current"]["window_DFT_half_max"][-1]
    m,raw=read(data,key(24,"plus-half",2));_,base=read(data,key(24,"bottom-reference"))
    if digest(raw)!=j["native_timings"]["plus-half"]["field_sha256"]:raise ValueError("Measurement identity mismatch.")
    t,signal,xyz=physical(raw);nt,background,_=physical(base);tt,z,support=envelope(t,signal)
    late=(t>=4750)&(t<=5750);noise=nt>=nt[-1]-25
    ratio=np.sqrt(np.mean(signal[late]**2,axis=0))/np.maximum(np.sqrt(np.mean(background[noise]**2,axis=0)),np.finfo(float).tiny)
    if 4750-max(stop for _,stop in WINDOWS)<=support:raise ValueError("A held-out input would overlap a training filter.")
    rows=[]
    for name,ids in GROUPS.items():
        for start,stop in WINDOWS:
            for depth in (48,72):
                rows.extend(fit(tt,z,name,ids,start,stop,depth,(8,10,12),1000*c["peak_um"],c["fwhm_nm"]))
    archive.write_text(json.dumps(rows,separators=(",",":"),allow_nan=False)+"\n")
    limited=[r for r in rows if r["forecast_pass"]];scored=limited if min(ratio)>=5 else []
    pairs=[r for r in scored if len(r["central_poles"])==2]
    def counts(entries):
        return {str(n):sum(len(r["central_poles"])==n for r in entries) for n in sorted({len(r["central_poles"]) for r in entries})}
    coverage={key:{str(x):sum(str(r[key])==str(x) for r in pairs) for x in sorted({str(r[key]) for r in rows})}
              for key in ("group","train","rank","depth")}
    branches=[];seps=[]
    for i in range(2):
        poles=[r["central_poles"][i] for r in pairs]
        if poles:
            lam=np.asarray([r["nm"] for r in poles]);q=np.asarray([r["q"] for r in poles])
            signed=[[r["phase_relative_to_drop_rad"][a] for r in poles] for a in range(5)]
            spreads=[arc(s) for s in signed]
            phase_counts=[sum(v is not None for v in s) for s in signed]
            phase_centers=[float(np.angle(np.mean(np.exp(1j*np.asarray([v for v in s if v is not None]))))) if n else None
                           for s,n in zip(signed,phase_counts)]
            branches.append(dict(wavelength_range_nm=[float(min(lam)),float(max(lam))],wavelength_span_nm=float(np.ptp(lam)),
                       q_range=[float(min(q)),float(max(q))],q_relative_span=float(np.ptp(q)/np.median(q)),
                       relative_signed_phase_spread_rad=spreads,signed_phase_eligible_views=phase_counts,
                       circular_mean_phase_relative_to_drop_rad=phase_centers,
                       stable_hz_phases=sum(v is not None and v<=.20 for v in spreads[:3])))
    for r in pairs:seps.append(r["central_poles"][1]["nm"]-r["central_poles"][0]["nm"])
    gates=dict(noise=min(ratio)>=5,enough_stable_pair_views=len(pairs)>=.9*len(rows),
               all_groups_represented=all(v>0 for group in coverage.values() for v in group.values()),
               branch_positions=len(branches)==2 and all(r["wavelength_span_nm"]<=.15 for r in branches),
               pair_separation=bool(seps) and min(seps)>=.12 and np.ptp(seps)<=.10,
               branch_q=len(branches)==2 and all(r["q_relative_span"]<=.2 for r in branches),
               signed_internal_phase=len(branches)==2 and all(r["stable_hz_phases"]>=2 for r in branches))
    positive=[control(i) for i in (1,2)]
    geo=m["config"]["geometry"]
    center=np.asarray(geo["shape"][:2])/2+np.array([geo["ring_x_shift_cells"],0])
    xy=xyz[:,:2]+.5-center
    return dict(protocol_sha256=digest(POLICY),field_sha256=digest(raw),reference_sha256=digest(base),
           native_id=m["native"]["performance"]["acquisition_id"],physical_native_planes_x_um=m["native_port_planes_x_um"],
           signed_channel_order=NAMES,ring_Hz_probe_xyz_grid=xyz.tolist(),
           ring_Hz_angles_rad=np.arctan2(xy[:,1],xy[:,0]).tolist(),training_windows=WINDOWS,test_window=[4750,5750],
           raw_late_to_matched_reference_rms=ratio.tolist(),filtered_support_um_over_c=support,number_of_models=len(rows),
           forecast_only_count=len(limited),signal_and_forecast_count=len(scored),qualified_doublet_count=len(pairs),
           modeled_central_counts_all=counts(rows),modeled_central_counts_when_forecasts_pass=counts(limited),
           conditioned_pair_branches=branches,conditioned_separation_range_nm=[min(seps),max(seps)] if seps else None,
           model_group_coverage=coverage,full_reconstructible_view_records_sha256=digest(archive),
           all_views_example=min(rows,key=lambda r:r["joint"] if r["joint"] is not None else float("inf")),
           synthetic_tests=positive,fixed_gates={k:bool(v) for k,v in gates.items()},
           unique_signed_doublet_qualified=bool(all(gates.values()) and all(c["passed"] for c in positive)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","physical","archive","output"):p.add_argument(name,type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.data,a.physical,a.archive),indent=2,allow_nan=False)+"\n")
