"""Signed power, apparent leakage and time isolation with two independent launches."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from scripts import measure_bend_isolation as run
from scripts import reduce_ring_directional_cuts as fit

ROOT = run.ROOT
sha = run.obs.sha
OLD = ROOT/"docs/verification/ring-directional-cuts.json.gz"
WAVES = fit.WAVES
EAST = (-45, 0, 45)
SITES = (*EAST, 180)
SHORT = [(h/2, offset/2) for h,offset in fit.WINDOWS]
PRIMARY = ("ccw","cw")


def stage(data, m, role):
    parent = ROOT/f"datasets/ring-matched-r{m}"
    file = data/f"r{m}-{role}.json"
    rec = json.loads(file.read_bytes())
    raw = file.with_suffix(".npz")
    if rec["angular_width"]!=run.WIDTH:
        raise ValueError("Acquisition mismatch")
    perf = rec["performance"]
    if (perf["platform"]!="gpu" or not perf["device"].startswith("cuda:")
            or perf["cells"]!=np.prod(perf["grid_shape"]) or perf["steps"]<=0
            or not 0 < perf["cuda_event_elapsed_seconds"] <= rec["through_export_seconds"]
            or not np.isclose(perf["simulated_time_fs"], perf["dt_seconds"]*1e15*perf["steps"])):
        raise ValueError("Device, native clock or cells invalid")
    event, = (v for v in [json.loads(f.read_bytes()) for f in data.glob(file.stem+"-*.telemetry.json")]
              if v["stage_sha256"]==sha(file) and v["returncode"]==0)
    rec.update(worker_wall_seconds=event["wall_s"], global_peak_mib=max(a[1] for a in event["samples"]))
    original, source, launch, g, main = run.prepare(parent,m,role)
    if sha(launch)!=rec["launch_sha256"] or source["source_and_offsets_sha256"]!=rec["source"] or g!=rec["geometry"]:
        raise ValueError("Different spatial source or registration")
    if role in PRIMARY:
        op = rec["operator"]
        if (op["min_pair_margin"] < -2e-7 or op["parent_inverse_sha256"]!=original["native"]["material_sha256"]
                or op["parent_links_sha256"]!=original["native"]["reciprocal_operator"]["links_sha256"]):
            raise ValueError("Isolated bend differs from loaded-wall origin")
    run.valid_stage(rec,parent,m,role,raw,main)
    with np.load(raw, allow_pickle=False) as f:
        dt = perf["dt_seconds"]*299792458*1e6
        stride = int(.2/dt)
        t = f["time_um_c"]
        end = 125 if role in PRIMARY else 158
        if (perf["steps"]!=len(t)*stride or abs(end-t[-1])>=stride*dt
                or not np.allclose(t,np.arange(1,len(t)+1)*stride*dt,rtol=0,atol=1e-12)):
            raise ValueError("Native sample clock inconsistent with requested duration")
        basis = {k:source["basis_sha256"][k] for k in ("basis_E_0","basis_H_0")}
        for k,v in (rec["source"]|basis).items():
            if hashlib.sha256(np.ascontiguousarray(f[k]).tobytes()).hexdigest()!=v:
                raise ValueError("Changed E/H or offsets")
        return rec,{k:f[k] for k in ("time_um_c","projections","ui","zi","basis_E_0","basis_H_0","cuts")}


def encode(a):
    return np.stack((a.real,a.imag),axis=-1).tolist()


def complex_pair(row):
    a = np.asarray(row["amplitudes_ri"])
    return a[:,0]+1j*a[:,1]


def wrong_fraction(a, direction):
    p = abs(a)**2
    if not np.isfinite(p).all() or p.sum()<=0:
        raise ValueError("No measurable directional pair")
    return float(p[1-direction]/p.sum())


def demix(ccw, cw, measured):
    """Two response columns, each divided by its co-directional coefficient."""
    if not abs(ccw[0]) or not abs(cw[1]):
        return None, None
    matrix = np.column_stack((ccw/ccw[0],cw/cw[1]))
    condition = float(np.linalg.cond(matrix))
    if not np.isfinite(condition) or condition>2:
        return None, None
    return np.linalg.solve(matrix,measured),condition


def packet(t, pulse, center, half, offset):
    lo,hi = center+offset-half, center+offset+half
    idx = np.argmax(np.where((t >= lo)&(t <= hi), pulse, -1.))
    if pulse[idx]<=0 or lo<t[0] or hi>t[-1]:
        raise ValueError("Empty or truncated window")
    edge = float(np.interp([lo,hi], t,pulse).max()/pulse[idx])
    peak = float(t[idx]-center)
    return dict(peak_offset_um_c=peak, edge_ratio=edge, isolated=bool(abs(peak)<=6 and edge<=.20))


def passage(raw, ref, loc, sign, center, dual, dx, bend, windows=SHORT):
    from scipy.signal import hilbert
    t = raw["time_um_c"]
    group = EAST.index(loc) if bend else list(run.obs.ANGLES).index(loc)
    region = slice(3*group,3*group+3)
    vector = raw["cuts"][:,region].astype(float)
    if not bend:
        np.testing.assert_array_equal(t,ref["time_um_c"])
        vector -= ref["cuts"][:,region]
    signal = vector[:,1].reshape(len(t),-1) @ dual.T
    envelope = abs(hilbert(signal[:,sign]))
    gates = [packet(t,envelope,center,h,d) for h,d in windows]
    other = abs(hilbert(signal[:,1-sign]))
    for row,(h,d) in zip(gates,windows,strict=True):
        row["opposite_isolated"] = packet(t,other,center,h,d)["isolated"] if np.any(other) else False
    original = [] if bend or windows!=SHORT else [packet(t,envelope,center,h,d) for h,d in fit.WINDOWS]
    bands = []
    for wave in WAVES:
        incoming = fit.incident(raw if bend else ref,wave)
        weights = np.stack(
            [fit.window(t,center+d,h,wave) for h,d in windows])/incoming
        fields = (weights @ vector.reshape(len(t),-1)).reshape(len(windows),*vector.shape[1:])
        projected = weights @ signal
        rows = []
        for j,(planes,coeff) in enumerate(zip(fields,projected,strict=True)):
            fits = [fit.fit_fields(planes,dx,k) for k in fit.ORDERS]
            direct = float(fit.flux(planes[1],dx))
            rows.append(dict(amplitudes_ri=encode(coeff), net_flux=direct,
                             opposite_share=wrong_fraction(coeff,sign),
                             direction_ok=bool(direct*(1-2*sign)>0), orders=fits))
        bands.append(dict(wavelength_um=wave, windows=rows))
    return dict(angle_deg=loc, path=PRIMARY[sign], center_um_c=center, packet=gates,
                current_count=sum(g["isolated"] for g in gates),
                previous_width_on_short_count=sum(g["isolated"] for g in original) if original else None,
                previous_width_on_short=original, bands=bands)


def evaluate(passage, controls):
    sign = PRIMARY.index(passage["path"])
    for j,band in enumerate(passage["bands"]):
        rows = band["windows"]
        orders = [r["orders"][1] for r in rows]
        amplitudes = np.asarray([complex_pair(r) for r in rows])
        max_share = max(r["opposite_share"] for r in rows)
        valid = passage["current_count"]==9 and all(r["direction_ok"] for r in rows)
        summary = dict(max_opposite_share=max_share, primary_isolated_and_signed=valid,
                       angular_pass_by_order=[sum(r["orders"][k]["check"] for r in rows) for k in range(3)],
                       all_signs_by_order=[sum(r["orders"][k]["sign_consistent"] for r in rows) for k in range(3)])
        band["summary"] = summary
        if controls is None:
            summary["control_pass"] = valid and max_share < .02 and all(r["check"] for r in orders)
            summary["all_orders_pass"] = summary["control_pass"] and min(summary["angular_pass_by_order"])==9
            continue
        summary["strong_simultaneous_reverse_claim"] = False
        if passage["angle_deg"] not in controls:
            summary["control_available"] = False
            continue
        columns = [v["bands"][j] for v in controls[passage["angle_deg"]]]
        floor = columns[sign]["summary"]["max_opposite_share"]
        reliable = all(c["summary"]["all_orders_pass"] for c in columns)
        corrected = []
        for i,item in enumerate(rows):
            pair,cond = demix(*(complex_pair(c["windows"][i]) for c in columns), amplitudes[i])
            item.update(condition_number=cond, demixed_ri=encode(pair) if pair is not None else None)
            if pair is not None:
                corrected.append(wrong_fraction(pair,sign))
        other = amplitudes[:,1-sign]
        span = fit.phasespan(other) if np.all(abs(other)>0) else None
        both_packets = all(p["isolated"] and p["opposite_isolated"] for p in passage["packet"])
        control_signs = all(min(c["summary"]["all_signs_by_order"])==9 for c in columns)
        strong = bool(valid and both_packets and reliable and control_signs and len(corrected)==9 and min(corrected) > max(.02,9*floor)
                      and min(row["opposite_share"] for row in rows)>max(.02,9*floor)
                      and min(summary["angular_pass_by_order"])==9
                      and min(summary["all_signs_by_order"])==9 and span is not None and span<=.05)
        summary.update(control_available=True, controls_qualified=reliable,
                       same_direction_bend_floor=floor, opposite_phase_span_rad=span,
                       strong_simultaneous_reverse_claim=strong)



def sensitivity(raw, ref, p, dual, dx, bend):
    """Secondary test using previous widths on short-pulse data. Never replaces primary test."""
    other = passage(raw,ref,p["angle_deg"],PRIMARY.index(p["path"]),p["center_um_c"],
                    dual,dx,bend,fit.WINDOWS)
    evaluate(other,None)
    return dict(count=other["current_count"], bands=[
        dict(max_opposite_share=v["summary"]["max_opposite_share"],
             angular_pass_by_order=v["summary"]["angular_pass_by_order"],
             angular24_and_packet_ok=v["summary"]["control_pass"] if bend else None,
             nominal_flux=v["windows"][4]["net_flux"],
             range_flux=[min(r["net_flux"] for r in v["windows"]),max(r["net_flux"] for r in v["windows"])])
        for v in other["bands"]])

def analyze(data, m):
    meta = []
    signals = {}
    for role in run.ROLES:
        record, signals[role] = stage(data,m,role)
        meta.append(record)
    for v in meta[:2]:
        if (v["operator"]["links_sha256"]!=meta[0]["operator"]["links_sha256"] or
                v["material_sha256"]!=meta[0]["material_sha256"]):
            raise ValueError("Bend differs across excitation directions")
    ref=signals["straight"]
    if meta[2]["source"]!=meta[3]["source"] or meta[0]["source"]!=meta[2]["source"]:
        raise ValueError("Lower launch differs")
    old, = (r for r in json.loads(gzip.decompress(OLD.read_bytes()))["records"] if r["mesh"]==m)
    if (old["stages"][1]["material_sha256"]!=meta[3]["material_sha256"]
            or old["stages"][1]["links_sha256"]!=meta[3]["operator"]["links_sha256"]):
        raise ValueError("Short pulse changed the ring")
    timing, = (r for r in json.loads(gzip.decompress(fit.TIMES.read_bytes()))["meshes"] if r["mesh"]==m)
    origin = timing["physical_arrival_centers_um_over_c"][0] - (6/.14-6/run.WIDTH)
    delay_per_degree = timing["group_index_from_straight"]*3.1*np.pi/180
    dx = 1/m
    dual = fit.weights(fit.basis(ref),dx)
    straight = [fit.check_straight(ref,w,dx,dual) for w in WAVES]
    if not all(b["passed"] for b in straight):
        raise ValueError("Straight control failed")
    controls = {}
    for loc in EAST:
        controls[loc] = []
        for sign,role in enumerate(PRIMARY):
            t = origin+(90+(1-2*sign)*loc)*delay_per_degree
            p = passage(signals[role],ref,loc,sign,t,dual,dx,True)
            evaluate(p,None)
            p["secondary_wide"] = sensitivity(signals[role],ref,p,dual,dx,True)
            controls[loc].append(p)
    device=[]
    for loc in SITES:
        for sign,role in enumerate(PRIMARY):
            oldpass, = (v for v in old["passages"] if v["angle_deg"]==loc and v["path"]==role)
            center = origin+((1-2*sign)*(loc+90) % 360)*delay_per_degree
            p = passage(signals["loaded"],ref,loc,sign,center,dual,dx,False)
            earlier = sum(w["packet"] for w in oldpass["waves"][1]["windows"])
            p.update(previous_count=earlier,improved=p["current_count"]>earlier)
            evaluate(p,controls)
            p["secondary_wide"] = sensitivity(signals["loaded"],ref,p,dual,dx,False)
            device.append(p)
    return dict(mesh=m,stages=meta,straight=straight,origin_um_c=origin,
                bends=[p for loc in EAST for p in controls[loc]],loaded=device)


def describe(record):
    print("mesh",record["mesh"],"control",record["straight"][1])
    for category in ("bends","loaded"):
        for trial in record[category]:
            band = trial["bands"][1]
            detail = band["summary"]
            print(category, trial["angle_deg"],trial["path"], trial.get("previous_count"),
                  trial["current_count"], trial.get("previous_width_on_short_count"),
                  f'{band["windows"][4]["net_flux"]:.7g}',f'{detail["max_opposite_share"]:.5g}',
                  detail["angular_pass_by_order"],detail.get("control_pass",detail.get("controls_qualified")))


def table(records):
    s=io.StringIO()
    out=csv.writer(s)
    out.writerow(["cells_per_um","study","angle_deg","path","wavelength_nm","halfwidth_um_c",
                  "shift_um_c","arrival_um_c","peak_offset_um_c","edge_ratio","isolated","opposite_isolated",
                  "net_signed_flux","CCW_real","CCW_imag","CW_real","CW_imag","opposite_fraction",
                  "order24_check","order24_signed_ok","condition","demixed_ccw_real","demixed_ccw_imag",
                  "demixed_cw_real","demixed_cw_imag","both_controls_pass"])
    for record in records:
        for kind in ("bends","loaded"):
            for p in record[kind]:
                for band in p["bands"]:
                    for (h,d),packet,row in zip(SHORT,p["packet"],band["windows"],strict=True):
                        corrected=row.get("demixed_ri") or [[None,None],[None,None]]
                        out.writerow([record["mesh"],kind,p["angle_deg"],p["path"],1e3*band["wavelength_um"],
                            h,d,p["center_um_c"],packet["peak_offset_um_c"],packet["edge_ratio"],packet["isolated"],packet["opposite_isolated"],
                            row["net_flux"],*row["amplitudes_ri"][0],*row["amplitudes_ri"][1],row["opposite_share"],
                            row["orders"][1]["check"],row["orders"][1]["sign_consistent"],row.get("condition_number"),
                            *corrected[0],*corrected[1],band["summary"].get("controls_qualified")])
    return s.getvalue()



def rejected(data):
    """Account for discarded GPU time separately. No rejected fields enter any measurement."""
    location = data/"excluded-empty-aperture"
    if not location.is_dir():
        return []
    path = location/"r24-cw.json"
    record = json.loads(path.read_bytes())
    log, = (json.loads(p.read_bytes()) for p in location.glob("r24-cw-*.telemetry.json"))
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as raw:
        shape = list(raw["cuts"].shape)
    if (shape[-2]!=0 or record["role"]!="cw" or record["mesh"]!=24
            or record["identity"]["acquisition"]!=run.FIRST_DRIVER
            or record["fields_sha256"]!=sha(path.with_suffix(".npz"))
            or log["stage_sha256"]!=sha(path)):
        raise ValueError("Mismatched rejected archive")
    return [dict(reason="Empty inward aperture on displaced CW tangent. No optical result.",
                 stage="r24-cw-rejected", field_shape=shape,fields_sha256=record["fields_sha256"],
                 worker_wall_seconds=log["wall_s"],global_peak_mib=max(s[1] for s in log["samples"]),
                 performance=record["performance"])]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--csv",type=Path)
    args=parser.parse_args()
    records = [analyze(args.data,m) for m in (24,28)]
    for r in records:
        describe(r)
    report = dict(protocol_sha256=sha(run.PROTOCOL), prior_passages_sha256=sha(OLD),
                  reducer_sha256=sha(__file__), timing_sha256=sha(fit.TIMES), basis_code_sha256=sha(fit.__file__),
                  signed_flux="Positive CCW. In loaded ring, matched lower straight subtracted, normalized to full straight input. Each bend uses its own full incoming projection.",
                  interpretation="Apparent leakage includes real reflection. Two-channel demixing is diagnostic only. No transfer of a single control to other sites. A short transit cannot give a scattering location or a resonance.",
                  excluded=rejected(args.data), orders=fit.ORDERS, windows_halfwidth_offset_um_c=SHORT,
                  old_width_test_um_c=fit.WINDOWS, records=records)
    def compress(obj):
        return gzip.compress(json.dumps(obj,allow_nan=False,separators=(",",":")).encode(),compresslevel=9,mtime=0)
    private = args.data/"bend-isolation-full.json.gz"
    private.write_bytes(compress(report))
    public=fit.public_view(report)
    for r,orig in zip(public["records"],records,strict=True):
        r["stages"]=orig["stages"]
    public["excluded"]=report["excluded"]
    public["decision_precision"]="Before rounding to eight significant figures. Native time records are unrounded."
    public["full_precision_sha256"]=sha(private)
    args.output.write_bytes(compress(public))
    if args.csv:
        args.csv.write_bytes(table(records).encode())
    print(args.output.stat().st_size)


if __name__=="__main__":
    main()
