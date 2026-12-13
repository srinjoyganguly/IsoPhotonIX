"""Can a first transit through one junction predict the loaded clockwise field?"""
import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

from scripts import measure_ring_junction as run
from scripts import reduce_bend_isolation as bend
from scripts import reduce_ring_directional_cuts as fit

sha = run.obs.sha
WINDOWS = fit.WINDOWS+bend.SHORT


def source(ref,wave,reverse):
    if not reverse:
        return fit.incident(ref,wave)
    t = ref["time_um_c"]
    f = (wave-1.55)/.03
    s = ref["projections"][:,0,:,1]
    a = np.exp(2j*np.pi*t/wave) @ ((1-f)*s[:,2]+f*s[:,3])*(t[1]-t[0])
    if not np.isfinite(a) or not abs(a):
        raise ValueError("Missing -x incident amplitude")
    return a


def acquire_record(data,m,role):
    rec = run.validate(data,m,role)
    p = rec["performance"]
    path = data/f"r{m}-{role}.json"
    events = [json.loads(f.read_bytes()) for f in data.glob(path.stem+"-*.telemetry.json")]
    event, = (r for r in events if r["stage_sha256"]==sha(path) and r["returncode"]==0)
    rec.update(worker_wall_seconds=event["wall_s"],board_peak_mib=max(s[1] for s in event["samples"]),
               receipt_sha256=sha(path))
    with np.load(path.with_suffix(".npz")) as f:
        raw = {k:f[k] for k in ("cuts","projections","time_um_c","basis_E_0","basis_H_0","ui","zi")}
    t = raw["time_um_c"]
    dt = p["dt_seconds"]*299792458e6
    stride = int(.2/dt)
    if (p["platform"]!="gpu" or p["device"]!="cuda:0" or p["grid_shape"]!=rec["geometry"]["shape"]
            or p["cells"]!=math.prod(p["grid_shape"]) or p["steps"]!=stride*len(t)
            or not math.isclose(p["simulated_time_fs"],p["steps"]*p["dt_seconds"]*1e15)
            or not 0<p["cuda_event_elapsed_seconds"]<=event["wall_s"]
            or abs(run.DURATION-t[-1])>=stride*dt or raw["cuts"].shape[:3]!=(len(t),13,4)
            or not np.all(np.any(raw["cuts"],axis=(0,2,3,4))) or not np.isfinite(raw["cuts"]).all()):
        raise ValueError("Invalid GPU stage or receiver")
    np.testing.assert_allclose(t,np.arange(1,len(t)+1)*stride*dt,atol=1e-12,rtol=0)
    return rec,raw


def terminal(g,grid,loc,ng,flanks):
    """Earliest guided PML return relative to the packet centre, less six sigma.

    Count the actual positive-weight Yee stencil, including staggered H.
    The upstream triplets get at least the seam bound (extra arc ignored).
    """
    m = g["resolution"]
    nx,ny,_ = g["shape"]
    i = 3*run.SITES.index(loc)
    xyz = grid["xyz_grid"][i:i+3] if flanks else grid["xyz_grid"][i+1:i+2]
    max_y = 0.
    for off in run.obs.OFFSETS:
        indices,weights = run.obs.stencil(xyz,g["shape"],off)
        iy = np.unravel_index(indices[weights>0],g["shape"])[1]
        max_y = max(max_y,float(max(iy)+off[1]-ny/2))
    # The downstream bus may return to the junction and relaunch either arm.
    distance = min(ny-2*g["pml"]-max_y,nx-1-2*g["pml"])/m
    return ng*distance-6/run.bend.WIDTH


def gate_mask(clearance):
    return [bool(clearance>h+d) for h,d in WINDOWS]


def straight(ref,dual,dx,reverse):
    result=[]
    t=ref["time_um_c"]
    for wave in fit.WAVES:
        a = np.exp(2j*np.pi*t/wave)*(t[1]-t[0])/source(ref,wave,reverse)
        f = np.tensordot(a,ref["cuts"][:,-1],axes=1)
        signed = float(fit.flux(f,dx))
        wrong = bend.wrong_fraction(dual@f.ravel(),int(reverse))
        if abs(signed-(-1 if reverse else 1))>.05 or wrong>=.02:
            raise ValueError("Straight signed power or opposite share failed")
        result.append(dict(net=signed,wrong=wrong))
    return result


def against_loaded(planes,actual,mode,expected,trace,dx,sign):
    held = fit.residual(actual,planes[1])
    net = float(fit.flux(actual,dx))
    error = abs(float(fit.flux(planes[1],dx))-net)/abs(net) if net else None
    phase = fit.background_change(mode[sign],expected[sign])
    ok = (net*(1-2*sign)>0 and held<=.15 and trace<=.15 and error is not None and error<=.05
          and phase is not None and phase<=.05)
    return dict(net=net,modal_ri=bend.encode(expected),field_error=held,flux_error=error,
                phase_error_rad=phase,numerical_pass=bool(ok))


def passage(raw,ref,loaded,loc,center,dx,dual,reverse,clearance):
    from scipy.signal import hilbert
    t = raw["time_um_c"]
    sign = int(loc in (180,225))
    i = 3*run.SITES.index(loc)
    j = i if reverse else 3*list(run.obs.ANGLES).index(loc)
    np.testing.assert_array_equal(t,ref["time_um_c"][:len(t)])
    v = raw["cuts"][:,i:i+3].astype(float)-ref["cuts"][:len(t),j:j+3]
    signal = v[:,1].reshape(len(t),-1) @ dual.T
    env = abs(hilbert(signal,axis=0))
    packets = []
    if not reverse:
        np.testing.assert_array_equal(t,loaded["time_um_c"][:len(t)])
        w = loaded["cuts"][:len(t),j+1].astype(float)-ref["cuts"][:len(t),j+1]
        actual = w.reshape(len(t),-1) @ dual.T
        truth = abs(hilbert(actual[:,sign]))
    for h,d in WINDOWS:
        p = bend.packet(t,env[:,sign],center,h,d)
        p["opposite_isolated"] = bend.packet(t,env[:,1-sign],center,h,d)["isolated"]
        p["centre_clear"],p["flanks_clear"] = (bool(vv>h+d) for vv in clearance)
        if not reverse:
            mask = abs(t-center-d)<=h
            p["loaded"] = bend.packet(t,truth,center,h,d)
            p["trace_error"] = float(np.linalg.norm((signal-actual)[mask,sign])/np.linalg.norm(actual[mask,sign]))
        packets.append(p)
    bands=[]
    for wave in fit.WAVES:
        weights = np.stack([fit.window(t,center+d,h,wave) for h,d in WINDOWS])/source(ref,wave,reverse)
        fields = (weights@v.reshape(len(t),-1)).reshape(len(weights),*v.shape[1:])
        if not reverse:
            predicted = (weights@w.reshape(len(t),-1)).reshape(len(weights),*w.shape[1:])
            expected = weights@actual
        rows=[]
        for k,(planes,coeff,p) in enumerate(zip(fields,weights@signal,packets,strict=True)):
            direct = float(fit.flux(planes[1],dx))
            modal = float(abs(coeff[0])**2-abs(coeff[1])**2)
            orders = [fit.fit_fields(planes,dx,order) for order in fit.ORDERS]
            direct_ok = bool(direct*(1-2*sign)>0 and modal*(1-2*sign)>0)
            eligible = p["isolated"] and p["centre_clear"] and p["flanks_clear"]
            for order in orders:
                order["net_sign_ok"] = bool(sum(order["signed_flux"])*(1-2*sign)>0)
            ok = direct_ok and all(a["check"] and a["sign_consistent"] and a["net_sign_ok"] for a in orders)
            row = dict(net=direct,modal_ri=bend.encode(coeff),modal_net=modal,sign_ok=direct_ok,
                       orders=orders,eligible=eligible)
            if not reverse:
                check = against_loaded(planes,predicted[k],coeff,expected[k],p["trace_error"],dx,sign)
                row["loaded"]=check
                eligible = eligible and p["loaded"]["isolated"]
                ok = ok and check["numerical_pass"]
            row["joint_eligible"]=eligible
            row["joint_pass"]=bool(ok) if eligible else None
            rows.append(row)
        bands.append(dict(wave_um=wave,windows=rows))
    return dict(launch="-x" if reverse else "+x",angle_deg=loc,center_um_c=center,
                direction=("CCW","CW")[sign],clearance_um_c=clearance,packets=packets,bands=bands)


def analyze(data,m):
    records,raw = {},{}
    for role in run.ROLES:
        records[role],raw[role] = acquire_record(data,m,role)
    a,b,c = records.values()
    if (a["operator"]!=c["operator"] or a["material_sha256"]!=c["material_sha256"]
            or b["source"]!=c["source"] or a["operator"]["min_pair_margin"] < -2e-7):
        raise ValueError("Inconsistent junction or reversed source")
    for role in ("straight","loaded"):
        parent,raw[role] = bend.stage(run.ROOT/"datasets/ring-leakage",m,role)
        if a["source"]!=parent["source"] or a["launch_sha256"]!=parent["launch_sha256"]:
            raise ValueError("Incompatible lower source")
    base = raw["straight"]
    dual = fit.weights(fit.basis(base),1/m)
    section = raw["reverse-straight"]
    np.testing.assert_allclose(fit.basis(section),fit.basis(base),rtol=2e-6,atol=1e-8)
    straight_checks = [straight(v,dual,1/m,bool(i)) for i,v in enumerate([base,section])]
    timing, = (r for r in json.loads(gzip.decompress(fit.TIMES.read_bytes()))["meshes"] if r["mesh"]==m)
    origin = timing["physical_arrival_centers_um_over_c"][0]-(6/.14-6/run.bend.WIDTH)
    ng = timing["group_index_from_straight"]
    g = a["geometry"]
    grid = run.receivers(g,"forward")
    results=[]
    for loc in run.SITES:
        center = origin+ng*3.1*np.pi*(.5 if loc in (0,180) else .25)
        margin = [terminal(g,grid,loc,ng,v) for v in (False,True)]
        for reverse in (False,True):
            role = "reverse" if reverse else "forward"
            r = passage(raw[role],section if reverse else base,raw["loaded"],loc,center,1/m,
                        dual,reverse,margin)
            results.append(r)
            windows = r["bands"][1]["windows"]
            print(m,role,loc,"wide/short",*[sum(x["isolated"] for x in r["packets"][i:i+9]) for i in (0,9)],
                  "net",windows[4]["net"],"loaded",windows[4].get("loaded",{}).get("net"),
                  "joint",sum(x["joint_pass"] is True for x in windows),flush=True)
    return dict(mesh=m,stages=list(records.values()),straight=straight_checks,passages=results)


def failures(data):
    rows=[]
    for path in sorted(data.glob("r*-*.telemetry.json")):
        event=json.loads(path.read_bytes())
        if event["returncode"]==0:
            continue
        log=path.with_name(path.name.removesuffix(".telemetry.json")+".log")
        if "Not equal to tolerance rtol=2e-06, atol=1e-08" not in log.read_text():
            raise ValueError("Unreviewed worker failure")
        rows.append(dict(stage=log.stem.rsplit("-",1)[0],attempt_id=sha(log),
                         worker_wall_seconds=event["wall_s"],returncode=event["returncode"],
                         board_peak_mib=max(s[1] for s in event["samples"]),
                         failure="Rejected source before propagation",steps=0))
    return rows


def encode(obj):
    return gzip.compress(json.dumps(obj,allow_nan=False,separators=(",",":")).encode(),mtime=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    records=[analyze(args.data,m) for m in (24,28)]
    report=dict(protocol_sha256=sha(run.PROTOCOL),reducer_sha256=sha(__file__),excluded=failures(args.data),
                timing_sha256=sha(fit.TIMES),prior_sha256=sha(run.PROTOCOL.with_name("bend-isolation.json.gz")),
                order=fit.ORDERS,original_then_short_halfwidth_offset_um_c=WINDOWS,
                convention="Positive CCW. First +x returns at 225 and west. Reverse control uses its own incident plane. Null joint tests are ineligible. No transfer of a bend leakage floor.",
                records=records)
    full=encode(report)
    path=args.data/"full.json.gz"
    if path.exists() and path.read_bytes()!=full:
        raise ValueError("Preserve existing full analysis")
    if not path.exists():
        with path.open("xb") as f:
            f.write(full)
    out=fit.public_view(report)
    for public,actual in zip(out["records"],records,strict=True):
        public["stages"]=actual["stages"]
    out.update(full_precision_sha256=sha(path),rounding="Diagnostics 8 significant digits after all decisions")
    with args.output.open("xb") as f:
        f.write(encode(out))
