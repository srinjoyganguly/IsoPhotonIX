"""Extract first-pass quarter-arc phases from the original signed 3D ring and matched control fields."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

from scripts.compare_ring_reference_dispersion import RECEIPTS
from scripts.loaded_ring_x_registration import ROOT, digest, key, read
from scripts.loaded_ring_x_spectra import WAVES, native, straight


LAMBDA = 1.55
PORTS = ("bottom", "right", "top")
ARCS = ((0,1,4), (1,2,4), (0,2,2))
PROTOCOL = ROOT/"docs/verification/ring-first-pass-arc-protocol.json"


def wrap(x):
    return np.angle(np.exp(1j*x))


def measured_windows(t, physical, background, centers, angles):
    cleaned = physical-background
    envelope = abs(hilbert(cleaned,axis=0))
    phasor = np.exp(2j*np.pi*t/LAMBDA)
    rows = []
    for half in (14,17,20):
        for offset in (-2,0,2):
            obs = []
            signals = []
            originals = []
            for n,expected in enumerate(centers):
                center=expected+offset
                if center-half<t[0] or center+half>t[-1]:
                    raise ValueError("A declared acquisition window would extend beyond the measured reference.")
                u=(t-center)/half; within=abs(u)<=1
                taper=np.ones_like(t)
                shoulder=(abs(u)>.65)&within
                taper[shoulder]=.5*(1+np.cos(np.pi*(abs(u[shoulder])-.65)/.35))
                taper[~within]=0
                w=phasor*taper*(t[1]-t[0])
                c=w@cleaned[:,n]; raw=w@physical[:,n]
                if min(abs(c),abs(raw))<=np.finfo(float).tiny:
                    raise ValueError("The arc probe has zero complex signal.")
                signals.append(c);originals.append(raw)
                idx=np.flatnonzero(within);peak=idx[np.argmax(envelope[idx,n])]
                left,right=np.interp([center-half,center+half],t,envelope[:,n])/envelope[peak,n]
                obs.append(dict(probe=PORTS[n],predicted_um_over_c=float(expected),observed_um_over_c=float(t[peak]),
                                left_edge_to_peak=float(left),right_edge_to_peak=float(right),
                                relative_background=float(abs(raw-c)/abs(c)),
                                packet_pass=bool(abs(t[peak]-expected)<=6 and max(left,right)<=.20)))
            arc_rows=[]
            for i,j,multiplier in ARCS:
                phase=np.angle(signals[j]/signals[i]); uncorrected=np.angle(originals[j]/originals[i])
                discrepancy=(angles[j]-angles[i])-(j-i)*np.pi/2
                arc_rows.append(dict(arc=PORTS[i]+"-"+PORTS[j],turns_per_round_trip=multiplier,
                    observed_phase_rad=float(phase),background_subtraction_change_rad=float(abs(wrap(phase-uncorrected))),
                    common_phase_rad={str(m):float(wrap(phase-m*discrepancy)) for m in (23,24,25)}))
            rows.append(dict(halfwidth_um_over_c=half,center_offset_um_over_c=offset,probes=obs,arcs=arc_rows))
    return rows


def controls():
    t=np.arange(0,148,.155)
    centers=np.array([55.,77.,99.]);angles=np.array([-np.pi/2,0,np.pi/2])
    phase=np.array([.2,.7,1.8])
    def packet(center,p):return np.exp(-.5*((t-center)/4)**2)*np.cos(-2*np.pi*t/LAMBDA+p)
    pure=np.column_stack([packet(c,p) for c,p in zip(centers,phase)])
    pure[:,1]+=.35*packet(121.,-1.2)
    good=np.column_stack([.02*packet(c,p+.18) for c,p in zip(centers,phase)])
    rows=measured_windows(t,pure+good,good,centers,angles)
    errors=[abs(wrap(a["observed_phase_rad"]-(phase[j]-phase[i]))) for w in rows
            for a,(i,j,_) in zip(w["arcs"],ARCS)]
    bad=np.zeros_like(pure);bad[:,1]=.8*packet(centers[1],phase[1]+np.pi/2)
    collision=measured_windows(t,pure+bad,bad,centers,angles)
    worst=max(v["background_subtraction_change_rad"] for w in collision for v in w["arcs"])
    return dict(known_phase_max_error_rad=float(max(errors)),all_clean_packets_isolated=all(q["packet_pass"] for w in rows for q in w["probes"]),
            overlapping_background_detected_rad=worst, passed=bool(max(errors)<=.01 and worst>.05 and all(q["packet_pass"] for w in rows for q in w["probes"])))


def mesh_record(path,mesh):
    src,ref=read(path,key(mesh,"bottom-reference"))
    dev,native_path=read(path,key(mesh,"plus-half"))
    g=dev["config"]["geometry"]
    clk=src["native"]["performance"]
    if (dev["source_reference_id"]!=clk["acquisition_id"] or src["basis_sha256"]!=dev["basis_sha256"] or
        src["source_and_offsets_sha256"]!=dev["source_and_offsets_sha256"] or
        g["shape"]!=src["config"]["geometry"]["shape"]):
        raise ValueError("The registered input/reference native identities differ.")
    info=straight(native(path,mesh,"bottom-reference"))
    near=(abs(WAVES-LAMBDA)<=.005)&info["valid"]
    if near.sum()<40:raise ValueError("Insufficient measured straight samples for a group delay.")
    ng=float(np.polyfit(2*np.pi/WAVES[near],info["beta"][-1,near],1)[0])
    if not 1<ng<10:raise ValueError("Unphysical straight guide group delay.")
    with np.load(ref) as a,np.load(native_path) as b:
        t=a["time_um_c"]; full_t=b["time_um_c"]
        if not np.array_equal(t,full_t[:len(t)]) or not np.array_equal(a["probe_xyz_grid"],b["probe_xyz_grid"]):
            raise ValueError("Matched ring/straight records did not measure coincident times and points.")
        coords=b["probe_xyz_grid"][[1,0,2]]
        xy=(coords[:,:2]-np.asarray(g["shape"][:2])/2+.5-np.array([g["ring_x_shift_cells"],0]))/mesh
        theta=np.unwrap(np.arctan2(xy[:,1],xy[:,0]))
        if np.max(abs(theta-[-np.pi/2,0,np.pi/2]))>.025:
            raise ValueError("Native staggered-angular coordinates differ from the declared points.")
        basis=a.get("projection_wavelengths_um",np.array([1.49,1.52,1.55,1.58,1.61]))
        band=np.flatnonzero(np.isclose(basis,LAMBDA,rtol=0,atol=1e-11))
        if len(band)!=1:raise ValueError("The matching straight pulse lacks its 1550 nm projection.")
        inp=a["projections"][:,0,band[0],0]
        source_t=float(t[np.argmax(abs(hilbert(inp)))])
        center_x=g.get("ring_x_shift_cells",0)/mesh
        distance=center_x-src["native_port_planes_x_um"][0]
        centers=source_t+ng*(distance+g["radius_um"]*(theta-theta[0]))
        physical=b["ring_Hz"][:len(t),[1,0,2]].astype(float)
        background=a["ring_Hz"][:,[1,0,2]].astype(float)
        runs=measured_windows(t,physical,background,centers,theta)
    receipt=ROOT/"docs/verification"/RECEIPTS[mesh]
    peaks=json.loads(receipt.read_bytes())["all_three_peaks"]
    peak_nm=[v["wavelength_um"]*1000 for v in peaks]
    return dict(mesh=mesh,native_port_x_um=src["native_port_planes_x_um"][0],
        group_index_from_straight=ng,straight_incident_peak_um_over_c=source_t,probe_xy_relative_to_center_um=xy.tolist(),
        probe_angles_rad=theta.tolist(),physical_arrival_centers_um_over_c=centers.tolist(),windows=runs,
        mean_fsr_nm=(peak_nm[-1]-peak_nm[0])/2,central_nm=peak_nm[1],
        reference_field_sha256=digest(ref),device_field_sha256=digest(native_path),
        source_acquisition_id=clk["acquisition_id"],device_acquisition_id=dev["native"]["performance"]["acquisition_id"],
        loaded_peak_receipt_sha256=digest(receipt))


def compare(a,b):
    given=b["central_nm"]-a["central_nm"]
    fsr=(a["mean_fsr_nm"]+b["mean_fsr_nm"])/2; arcs=[]
    for k,(i,j,multiplier) in enumerate(ARCS):
        diffs=[];pres=[];packets=True;bg=[]
        for earlier,later in zip(a["windows"],b["windows"],strict=True):
            for w in (earlier,later):
                packets &= w["probes"][i]["packet_pass"] and w["probes"][j]["packet_pass"]
                bg.append(w["arcs"][k]["background_subtraction_change_rad"])
            x,y=earlier["arcs"][k],later["arcs"][k]
            for m in ("23","24","25"):
                diffs.append(float(wrap(y["common_phase_rad"][m]-x["common_phase_rad"][m])))
        center=diffs[0]
        ordered=center+wrap(np.asarray(diffs)-center)
        pres=ordered*multiplier*fsr/(2*np.pi)
        spread=float(np.ptp(ordered));qualified=bool(packets and spread<=.05 and max(bg)<=.05)
        arcs.append(dict(arc=PORTS[i]+"-"+PORTS[j],phase_change_range_rad=[float(min(ordered)),float(max(ordered))],
            range_rad=spread,all_required_packets_isolated=bool(packets),worst_background_phase_change_rad=max(bg),
            arc_qualified=qualified,conditional_shift_range_nm=[float(min(pres)),float(max(pres))],
            all_predictions_within_0p30_nm=bool(qualified and np.max(abs(pres-given))<=.30)))
    d0,d1=(np.array(r["conditional_shift_range_nm"]) for r in arcs[:2])
    agreement=float(max(abs(d0[0]-d1[1]),abs(d0[1]-d1[0])))
    return dict(actual_central_shift_nm=given,mean_fsr_nm=fsr,arcs=arcs,maximum_quarter_prediction_difference_nm=agreement,
                uniform_arc_cause_identified=bool(all(v["all_predictions_within_0p30_nm"] for v in arcs) and agreement<=.30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("r20","r24","r28","output"):p.add_argument(arg,type=Path)
    a=p.parse_args();known=controls()
    if not known["passed"]:raise SystemExit("The independent signed traveling-pulse controls failed.")
    results=[mesh_record(data,r) for data,r in zip((a.r20,a.r24,a.r28),(20,24,28))]
    report=dict(schema=1,protocol_sha256=digest(PROTOCOL),method_sha256=digest(Path(__file__)),controls=known,meshes=results,
        comparisons={f"r{u['mesh']}_to_r{v['mesh']}":compare(u,v) for u,v in zip(results,results[1:])},
        scope="Three signed native probes include the two bus junctions. Failure of the first-arrival isolation or phase gates prevents localization. Counterpropagating waves reach the top together. These common-field ratios cannot uniquely distinguish coupler scattering, Cartesian bend dispersion, or modal mixing.")
    with a.output.open("wb") as file,gzip.GzipFile(filename="",mode="wb",fileobj=file,mtime=0) as blob:
        blob.write((json.dumps(report,separators=(",",":"),allow_nan=False)+"\n").encode())
