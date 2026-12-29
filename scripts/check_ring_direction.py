"""Test angular separation on known waves and predict an unsampled central field."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import reduce_ring_arm as arm
from scripts.reduce_ring_arm import fit, run, sha, WINDOWS

RULE = run.PROTOCOL.with_name("ring-direction-check-protocol.json")
DELTA = np.deg2rad(2.)


def pair(mode, dx):
    plus = mode.real/np.sqrt(fit.flux(mode.real,dx))
    minus = plus.copy()
    minus[2:] *= -1
    dual = fit.weights(mode,dx)
    basis = np.stack([plus,minus])
    np.testing.assert_allclose(dual@basis.reshape(2,-1).T,np.eye(2),atol=1e-12)
    return basis,dual


def transport(flanks, order, basis, dual):
    """No central input. Rows correspond to increasing angle and columns to direction."""
    if flanks.shape!=(2,*basis.shape[1:]):
        raise ValueError("Expected exactly two measured planes")
    amplitudes = flanks.reshape(2,-1)@dual.T
    rotation = np.exp(1j*order*DELTA*np.array([[1,-1],[-1,1]]))
    a = (amplitudes*rotation).mean(axis=0)
    return a,np.tensordot(a,basis,axes=1)


def analytic(basis,dual,dx):
    rows=[]
    for small in (0.,.001,.01):
        truth=np.array([1.,1j*small])
        phase=np.exp(24j*DELTA*np.outer([-1,0,1],[1,-1]))
        wave=np.tensordot(phase*truth,basis,axes=1)
        for m in fit.ORDERS:
            scalar=fit.split(wave,m)
            a,pred=transport(wave[[0,2]],m,basis,dual)
            ratio=.5*(np.cos(24*DELTA)/np.cos(m*DELTA)-np.sin(24*DELTA)/np.sin(m*DELTA))
            if not small:
                np.testing.assert_allclose(scalar[1],ratio*basis[0],atol=1e-12,rtol=0)
            powers=fit.flux(scalar,dx)
            exact=ratio**2-(small*np.sin((m+24)*DELTA)/np.sin(2*m*DELTA))**2
            np.testing.assert_allclose(exact,powers[1],rtol=0,atol=1e-12)
            coeff_error=float(abs(a-truth).max())
            rows.append(dict(return_im=small,order=m,scalar_reverse_power=float(powers[1]),
                analytic_signed_power=float(exact),analytic_null=bool(m==24 and not small),
                scalar_field_error=fit.residual(wave[1],scalar.sum(axis=0)),
                scalar_sign_ok=bool(powers[0]>=0 and powers[1]<=0),transport_coeff_error=coeff_error,
                transport_field_error=fit.residual(wave[1],pred),transport_reverse_power=-float(abs(a[1])**2),
                transport_pass=bool(coeff_error<=.001 and (small>0 or abs(a[1])<=1e-12))))
    return rows


def compare(planes,order,basis,dual,dx,direction):
    a,pred=transport(planes[[0,2]],order,basis,dual)
    centre=planes[1]
    actual=dual@centre.ravel()
    dominant=int(np.argmax(abs(actual)))
    phase=fit.background_change(a[dominant],actual[dominant])
    field=fit.residual(centre,pred)
    flux=float(fit.flux(centre,dx))
    power=abs(float(fit.flux(pred,dx))-flux)/abs(flux) if flux else None
    scalar=fit.fit_fields(planes,dx,order)
    correct=(1-2*direction)*flux>0
    scalar_ok=(correct and scalar["check"] and scalar["sign_consistent"] and
               (1-2*direction)*sum(scalar["signed_flux"])>0)
    return dict(field=field,power=power,phase=phase,dominant=dominant,scalar=scalar,scalar_ok=bool(scalar_ok),
                passed=bool(correct and phase is not None and phase<=.05 and field<=.15
                            and power is not None and power<=.05))


def analyze(data,record):
    m=record["mesh"]
    raw={}
    for saved in record["stages"]:
        k=saved["role"]
        row,raw[k]=arm.stage(data,m,k)
        if row!=saved:
            raise ValueError("Different full-precision stage")
    basis,dual=pair(fit.basis(raw["straight"]),1/m)
    output=dict(mesh=m,synthetic=analytic(basis,dual,1/m),cuts=[])
    details=[]
    for i,cut in enumerate(record["passages"]):
        for col,role in enumerate(("open","long-open","loaded")):
            ref=raw["long-straight" if col==1 else "straight"]
            t=ref["time_um_c"]
            section=slice(3*i,3*i+3)
            fields=raw[role]["cuts"][:,section].astype(float)-ref["cuts"][:,section]
            rows=[]
            for wave in fit.WAVES:
                w=np.stack([fit.window(t,cut["centre_um_c"]+d,h,wave) for h,d in WINDOWS])
                spectra=(w/fit.incident(ref,wave))@fields.reshape(len(t),-1)
                for j,planes in enumerate(spectra.reshape(len(w),*fields.shape[1:])):
                    valid=cut["packets"][j]["eligible"][col]
                    if col==2:
                        valid=valid and min(cut["guard_um_c"][0])>sum(WINDOWS[j])
                    scores=[compare(planes,o,basis,dual,1/m,int(i!=0)) for o in fit.ORDERS]
                    rows.append(dict(eligible=valid,scores=scores))
            def decisions(key):
                return "".join("-" if not row["eligible"] else
                               ("P" if all(v[key] for v in row["scores"]) else "F") for row in rows)
            selected=[max(score["field"] for score in r["scores"]) for r in rows if r["eligible"]]
            output["cuts"].append(dict(role=role,angle=cut["angle"],scalar=decisions("scalar_ok"),
                transport=decisions("passed"),field_range=[min(selected),max(selected)] if selected else None))
            details.append(rows)
    return output,details


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    parent=args.data/"full.json.gz"
    saved=json.loads(gzip.decompress(parent.read_bytes()))
    if (sha(arm.__file__)!=saved["reducer_sha256"] or sha(run.PROTOCOL)!=saved["protocol_sha256"]
            or [r["mesh"] for r in saved["records"]]!=[24,28]):
        raise ValueError("Unregistered arm comparison")
    records,details=zip(*(analyze(args.data,r) for r in saved["records"]),strict=True)
    raw=arm.original.encode(details)
    full=args.data/"direction.json.gz"
    if not full.exists():
        with full.open("xb") as f:
            f.write(raw)
    if full.read_bytes()!=raw:
        raise ValueError("Different directional replay")
    result=dict(protocol_sha256=sha(RULE),reducer_sha256=sha(__file__),parent=sha(parent),
        full_precision=sha(full),records=records,order="Two registered wavelengths then 18 windows, P pass F fail - ineligible")
    with args.output.open("xb") as f:
        f.write(arm.original.encode(result))
