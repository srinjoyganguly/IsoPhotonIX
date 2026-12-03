"""Resolve the angular residues of two close temporal modes using separate port-only pole fits."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.identify_long_ring_poles import WINDOWS
from scripts.joint_ring_poles import FC, envelope
from scripts.loaded_ring_x_registration import ROOT, digest
from scripts.ring_azimuthal_receiver import angular_spectrum

PROTOCOL=ROOT/"docs/verification/ring-long-azimuth-protocol.json"


def temporal_models(t,ports,ranks=(8,10,12),depths=(48,72),windows=WINDOWS):
    """Calculate poles using ports alone so interior field residues are independently tested."""
    dt=t[1]-t[0]
    for lo,hi in windows:
        train=(t>=lo)&(t<=hi);late=(t>=4750)&(t<=5750)
        source=ports[train];scale=np.sqrt(np.mean(abs(source)**2,axis=0))
        if np.any(scale<=0):raise ValueError("Zero signed reference port.")
        source=source/scale;nchan=source.shape[1]
        for depth in depths:
            n=len(source)-depth
            hankel=np.stack([source[i:i+n].T for i in range(depth+1)]).reshape((depth+1)*nchan,n)
            u,s,vh=np.linalg.svd(hankel[:-nchan],full_matrices=False)
            for rank in ranks:
                if len(s)<rank or s[rank-1]<s[0]*1e-12:continue
                subspace=(u[:,:rank].conj().T@hankel[nchan:]@vh[:rank].conj().T)/s[None,:rank]
                roots=np.log(np.linalg.eigvals(subspace).astype(complex))
                wavelength=1000/(FC-roots.imag/(2*np.pi*dt))
                yield (dict(train=[lo,hi],depth=depth,rank=rank),train,late,roots,wavelength)


def pair_components(field):
    """Summarize signs with an orientation-invariant, bounded counter-direction fraction."""
    theta=2*np.pi/len(field)
    coeff=angular_spectrum(field)
    pair={m:abs(coeff[m])**2+abs(coeff[-m])**2 for m in range(18,31)}
    order=max(pair,key=pair.get);floor=1e-35
    total=np.sum(abs(coeff[1:])**2)
    rows=[]
    for array,offset in ((field,0),(field[::2],0),(field[1::2],theta)):
        angular=angular_spectrum(array,offset)
        pos,neg=angular[order],angular[-order]
        norm=np.hypot(abs(pos),abs(neg))
        if norm<=floor:return None
        # Rephase the pair to its strongest component before measuring subsampling error.
        pairvec=np.array([pos,neg])/norm
        if not rows: anchor=int(np.argmax(abs(pairvec)))
        aligned=pairvec*np.exp(-1j*np.angle(pairvec[anchor]))
        rows.append((float(abs(neg/norm)**2),aligned))
    subsample=float(max(abs(a-b) for a,_ in rows for b,_ in rows))
    full=rows[0][1];complex_error=max(float(np.max(abs(v-full))) for _,v in rows)
    return dict(order=order,pair_fraction=float(pair[order]/total) if total>floor else 0.,
                negative_fraction=rows[0][0],negative_fraction_subsampling_spread=subsample,
                normalized_pair_abs=abs(full).tolist(),relative_phase_rad=float(np.angle(full[1]*full[0].conj())),
                normalized_complex_subsampling_error=complex_error)


def separation(t,ports,rings,bands,**options):
    if rings.ndim!=3 or rings.shape[-1]!=128:raise ValueError("Expected 128 signed interior fields per radius.")
    shape=rings.shape;flat=rings.reshape((len(t),-1));rows=[]
    for label,train,late,roots,wavelength in temporal_models(t,ports,**options):
        dt=t[1]-t[0];start=t[train][0]
        matches=[np.flatnonzero((wavelength>=lo-.10)&(wavelength<=hi+.10)&(roots.real<0)) for lo,hi in bands]
        row=dict(**label,central_pole_counts=list(map(len,matches)))
        if any(len(group)!=1 for group in matches):
            rows.append(row);continue
        solve=np.exp(np.arange(train.sum())[:,None]*roots)
        amplitudes=np.linalg.lstsq(solve,flat[train],rcond=1e-12)[0]
        projection=np.exp(np.rint((t[late]-start)/dt)[:,None]*roots)@amplitudes
        error=(projection-flat[late]).reshape((-1,*shape[1:]));truth=rings[late]
        radial=np.linalg.norm(error,axis=(0,2))/np.linalg.norm(truth,axis=(0,2))
        denom=np.linalg.norm(truth,axis=0);peaks=denom.max(axis=1,keepdims=True)
        angles=np.linalg.norm(error,axis=0)/np.maximum(denom,peaks*1e-12)
        # A true node without a resolvable local field cannot count toward the 90% threshold.
        fractions=np.mean((angles<=.25)&(denom>peaks*1e-12),axis=-1)
        row.update(whole_radius_RMS=radial.tolist(),eligible_forecast_angle_fraction=fractions.tolist(),
                   forecast_pass=bool(np.all(radial<=.15) and np.all(fractions>=.9)))
        row["branches"]=[]
        for group in matches:
            idx=group[0]
            field=amplitudes[idx].reshape(shape[1:])*np.exp((1700-start)/dt*roots[idx])
            row["branches"].append(dict(wavelength_nm=float(wavelength[idx]),radii=[pair_components(v) for v in field]))
        rows.append(row)
    return rows


def control(count):
    """Independent real-valued rotating, oppositely biased fields with extraneous spectral lines."""
    t=np.arange(0,6400,.2);theta=2*np.pi*np.arange(128)/128
    lam=[1551.49,1551.94][:count]+[1542.35,1561.3]
    quality=[1150.,1210.][:count]+[970.,1250.]
    ratio=[.27*np.exp(.61j),2.15*np.exp(-.83j)][:count]+[.37j,-.78j]
    orders=[24,24][:count]+[23,25]
    signal=np.exp(t[:,None]*((-np.pi/np.asarray(quality)-2j*np.pi)*1000/np.asarray(lam)))
    ports=np.real(signal@np.array([[1+.23j+.2*i, .62-.38j*i] for i in range(len(lam))]))
    fields=np.stack([np.exp(1j*m*theta)+r*np.exp(-1j*m*theta) for m,r in zip(orders,ratio)])
    tt,port_env,_=envelope(t,ports)
    _,field_env,_=envelope(t,np.real(signal@fields).astype(np.float32))
    rows=separation(tt,port_env,field_env[:,None,:],[(1551.48,1551.50),(1551.93,1551.96)],
                    ranks=(len(lam),),depths=(48,),windows=((600,2400),))
    if len(rows)!=1:raise ValueError("Expected one known-control temporal model.")
    row=rows[0];errors=[]
    if count==2 and row.get("forecast_pass"):
        for branch,r in zip(row["branches"],ratio):
            m=branch["radii"][0];expect=abs(r)**2/(1+abs(r)**2)
            errors.append(dict(fraction_error=abs(m["negative_fraction"]-expect),
                               phase_error_rad=float(abs(np.angle(np.exp(1j*(m["relative_phase_rad"]-np.angle(r)))))),
                               found_order=m["order"]))
    passed=(row["central_pole_counts"]==[1,0]) if count==1 else (len(errors)==2 and
              all(e["fraction_error"]<=.01 and e["phase_error_rad"]<=.1 and e["found_order"]==24 for e in errors))
    return dict(known_modes=count,actual_fit=row,errors=errors,passed=bool(passed))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--control",type=Path,required=True);a=p.parse_args()
    tests=[control(i) for i in (1,2)]
    rec=dict(procedure_sha256=digest(Path(__file__)),protocol_sha256=digest(PROTOCOL),manufactured_controls=tests,
             controls_passed=all(r["passed"] for r in tests))
    a.control.write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    if not rec["controls_passed"]:raise SystemExit("Known angular temporal controls failed.")
