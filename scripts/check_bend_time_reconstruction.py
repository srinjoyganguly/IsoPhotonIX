"""Secondary spatial filtering on short-pulse TE traces. No fitted pulse delays."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import reduce_bend_isolation as original
from scripts import reduce_ring_directional_cuts as base

EVIDENCE = original.ROOT/"docs/verification"
PROTOCOL = EVIDENCE/"bend-time-reconstruction-protocol.json"
PRIOR = EVIDENCE/"bend-isolation.json.gz"
OMEGA = 2*np.pi/1.55


def filter_band(omega):
    distance = np.abs(omega-OMEGA)/.28
    roll = np.clip(distance-2.5,0,1)
    return np.where(distance>=3.5,0.,.5*(1+np.cos(np.pi*roll)))


def project_pair(left, right, phase):
    """Invert [[exp(+ip),exp(-ip)],[exp(-ip),exp(+ip)]] for rFFT data."""
    if np.any(np.abs(np.sin(2*phase))<1e-4):
        raise ValueError("Degenerate receiver spacing")
    symmetric = (left+right)/(2*np.cos(phase))
    antisymmetric = (left-right)/(2j*np.sin(phase))
    return (symmetric+antisymmetric)/2, (symmetric-antisymmetric)/2


def recover(t, trace, ng, order):
    """trace[t, receiver, TE channel]. Only the two outer receivers enter the solve."""
    dt=t[1]-t[0]
    if dt<=0 or not np.allclose(np.diff(t),dt,rtol=0,atol=1e-12):
        raise ValueError("Uniform native clock required")
    if trace.shape!=(len(t),3,2) or not np.isrealobj(trace) or not np.isfinite(trace).all():
        raise ValueError("Expected three real, finite, two-channel traces")
    n=1<<(4*len(t)-1).bit_length()
    omega=2*np.pi*np.fft.rfftfreq(n,dt)
    filt=filter_band(omega)
    mask=filt>0
    if not np.any(mask):
        raise ValueError("No resolved pulse band")
    spectra=np.fft.rfft(trace,n=n,axis=0) * filt[:,None,None]
    left,right=spectra[mask,0],spectra[mask,2]
    phase=(order+3.1*ng*(omega[mask]-OMEGA))*np.deg2rad(2)
    ccw,cw=project_pair(left,right,phase[:,None])

    def analytic(values):
        full=np.zeros((n,2),complex)
        full[np.flatnonzero(mask)]=2*values
        return np.fft.ifft(full,axis=0)[:len(t)]
    return (analytic(spectra[mask,1]), analytic(ccw+cw),
            analytic(np.column_stack((ccw[:,0],cw[:,1]))))


def compare(t, traces, ng, passage, sign):
    center=passage["center_um_c"]
    zone=np.abs(t-center)<=17
    if zone.sum()<5 or center-17<t[0] or center+17>t[-1]:
        raise ValueError("Insufficient support for receiver comparison")

    def metrics(signal):
        energy=np.sum(abs(signal[zone])**2,axis=0)
        if np.min(energy)<=0 or not np.isfinite(energy).all():
            raise ValueError("No two-channel signal")
        envelope=abs(signal[:,sign])
        windows=[original.packet(t,envelope,center,h,d) for h,d in base.WINDOWS]
        return dict(opposite_energy_share=float(energy[1-sign]/energy.sum()),
                    passed=sum(w["isolated"] for w in windows),
                    edges=[w["edge_ratio"] for w in windows],
                    peaks_um_c=[w["peak_offset_um_c"] for w in windows])
    orders=[]
    for order in base.ORDERS:
        measured,predicted,filtered=recover(t,traces,ng,order)
        rms=np.linalg.norm(predicted[zone]-measured[zone],axis=0)/np.linalg.norm(measured[zone],axis=0)
        joint=np.linalg.norm(predicted[zone]-measured[zone])/np.linalg.norm(measured[zone])
        orders.append(dict(order=order,channel_errors=rms.tolist(),joint_error=float(joint),**metrics(filtered)))
    return dict(path=passage["path"],angle_deg=passage["angle_deg"],center_um_c=center,
                original_pass=passage["secondary_wide"]["count"],baseline=metrics(measured),orders=orders)


def accepted(loaded, controls):
    """Both drive directions must be supported on this same cut."""
    relevant=[r for r in controls if r["angle_deg"]==loaded["angle_deg"]]
    if loaded["path"]!="cw" or len(relevant)!=2 or {r["path"] for r in relevant}!=set(original.PRIMARY):
        return False
    if any([p["order"] for p in row["orders"]]!=list(base.ORDERS) for row in [*relevant,loaded]):
        return False
    adequate=all(v["opposite_energy_share"]<.02 and v["joint_error"]<=.15 and
                 v["opposite_energy_share"]<=r["baseline"]["opposite_energy_share"]
                 for r in relevant for v in r["orders"])
    return adequate and all(v["passed"]>loaded["baseline"]["passed"] and v["joint_error"]<=.15
                            for v in loaded["orders"])


def measure(folder,prior,ng):
    m=prior["mesh"]
    def stage(role):
        meta,arrays=original.stage(folder,m,role)
        if meta!=next(s for s in prior["stages"] if s["role"]==role):
            raise ValueError("Unregistered acquisition or telemetry")
        return arrays
    ref=stage("straight")
    dual=base.weights(base.basis(ref),1/m)
    controls=[]
    measured=[]
    for role in ("ccw","cw","loaded"):
        raw=stage(role)
        t=raw["time_um_c"]
        device=role=="loaded"
        if device:
            np.testing.assert_array_equal(t,ref["time_um_c"])
        angles=list(original.run.obs.ANGLES) if device else original.EAST
        for gate in prior["loaded" if device else "bends"]:
            if gate["path"]!=("cw" if device else role):
                continue
            index=3*angles.index(gate["angle_deg"])
            band=slice(index,index+3)
            field=raw["cuts"][:,band].astype(float)
            if device:
                field-=ref["cuts"][:,band]
            traces=field.reshape(len(t),3,-1) @ dual.T
            result=compare(t,traces,ng,gate,original.PRIMARY.index(gate["path"]))
            if device:
                result["supported_improvement"]=accepted(result,controls)
                measured.append(result)
            else:
                controls.append(result)
    return dict(mesh=m,ng=ng,controls=controls,loaded=measured)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    report=json.loads(gzip.decompress(PRIOR.read_bytes()))
    if (report["timing_sha256"]!=base.sha(base.TIMES) or report["reducer_sha256"]!=base.sha(original.__file__)
            or report["basis_code_sha256"]!=base.sha(base.__file__)):
        raise ValueError("Wrong input analysis")
    delays={r["mesh"]:r["group_index_from_straight"] for r in json.loads(gzip.decompress(base.TIMES.read_bytes()))["meshes"]}
    result=dict(prior_sha256=base.sha(PRIOR),protocol_sha256=base.sha(PROTOCOL),worker_sha256=base.sha(__file__),
                gates_halfwidth_offset_um_c=base.WINDOWS,orders=base.ORDERS,
                measurements=[measure(a.data,r,delays[r["mesh"]]) for r in report["records"]],
                scope="Secondary diagnostic only. Energy integrates analytic TE envelopes in time. Compare only to the same filtered band. Errors use the held-out centre.")
    content=(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n").encode()
    a.out.write_bytes(gzip.compress(content,mtime=0) if a.out.suffix==".gz" else content)
    for group in result["measurements"]:
        for key in ("controls","loaded"):
            for v in group[key]:
                nominal=v["orders"][1]
                print(group["mesh"], key, v["angle_deg"], v["path"], v["original_pass"],v["baseline"]["passed"],
                      [p["passed"] for p in v["orders"]],format(v["baseline"]["opposite_energy_share"],".5g"),
                      format(nominal["opposite_energy_share"],".5g"),format(nominal["joint_error"],".5g"),
                      v.get("supported_improvement",""))


if __name__=="__main__":
    main()
