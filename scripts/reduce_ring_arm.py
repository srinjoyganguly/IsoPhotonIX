"""Test a loaded-ring prediction and isolate the effect of moving the upper CPML."""
import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

from scripts import measure_ring_arm as run
from scripts import reduce_ring_junction as original
from scripts.reduce_ring_junction import bend, fit, sha, WINDOWS


def stage(data, mesh, role):
    record = run.validate(data,mesh,role)
    file = data/f"r{mesh}-{role}.json"
    events = [(p,json.loads(p.read_bytes())) for p in data.glob(file.stem+"-*.telemetry.json")]
    (telemetry,event), = [(p,e) for p,e in events if e["stage_sha256"]==sha(file) and e["returncode"]==0]
    log = telemetry.with_suffix("").with_suffix(".log")
    if not event["samples"] or event["errors"]:
        raise ValueError("Incomplete board telemetry")
    record.update(receipt_sha256=sha(file),worker_wall_seconds=event["wall_s"],
                  board_peak_mib=max(q[1] for q in event["samples"]),
                  telemetry_sha256=sha(telemetry),log_sha256=sha(log),
                  cuda_allocation_failures=log.read_bytes().count(b"CUDA_ERROR_OUT_OF_MEMORY"))
    with np.load(file.with_suffix(".npz")) as f:
        raw = {k:f[k] for k in ("time_um_c","cuts","projections","basis_E_0","basis_H_0","ui","zi","xyz_grid")}
    t, cuts = raw["time_um_c"], raw["cuts"]
    p, g = record["performance"], record["geometry"]
    step = p["dt_seconds"]*299792458e6
    stride = int(.2/step)
    samples,remainder=divmod(round(run.DURATION/step),stride)
    if (not math.isclose(step,.99/math.sqrt(3)/mesh,rel_tol=1e-13) or len(t)!=samples
            or not p.get("acquisition_id")):
        raise ValueError("Unexpected physical clock or step count")
    record.update(requested_steps=round(run.DURATION/step),unsampled_tail_steps=remainder)
    if (p["platform"]!="gpu" or p["device"]!="cuda:0" or not 0<p["cuda_event_elapsed_seconds"]<=event["wall_s"]
            or p["cells"]!=math.prod(g["shape"]) or p["grid_shape"]!=g["shape"]
            or p["steps"]!=stride*len(t) or abs(t[-1]-run.DURATION)>=stride*step
            or not math.isclose(p["simulated_time_fs"],p["dt_seconds"]*1e15*p["steps"])
            or cuts.shape!=(len(t),len(raw["xyz_grid"]),4,len(raw["ui"]),len(raw["zi"]))
            or not np.isfinite(cuts).all() or not np.any(cuts,axis=(0,2,3,4)).all()):
        raise ValueError("Invalid CUDA acquisition")
    np.testing.assert_allclose(t,np.arange(1,len(t)+1)*stride*step,atol=1e-12,rtol=0)
    return record,raw


def guard(g, xyz, ng):
    # All y coordinates are measured from the original seam, even in the longer box.
    nx,ny,_ = g["shape"]
    m = g["resolution"]
    seam = g["seam_index"]
    maximum = 0.
    for off in run.obs.OFFSETS:
        indices,w = run.obs.stencil(xyz,g["shape"],off)
        y = np.unravel_index(indices[w>0],g["shape"])[1]
        maximum = max(maximum, max(y)+off[1]-seam)
    distance = min(2*(ny-seam-g["pml"])-maximum,nx-1-2*g["pml"])/m
    return float(ng*distance-6/run.bend.WIDTH)


def arm_probes(fields, ref, g, t0, ng, dual):
    from scipy.signal import hilbert
    t = ref["time_um_c"]
    m = g["resolution"]
    positions = ref["xyz_grid"][9:-1,0,0,1]
    end = (g["shape"][1]-g["pml"]-g["seam_index"])/m
    result = []
    for i,index in enumerate(positions):
        side = i%2
        sign = 1-2*side
        y = float((index-g["seam_index"])/m)
        v = fields[:,9+i].astype(float)-ref["cuts"][:,9+i]
        channels = v.reshape(len(t),-1)@dual.T
        envelope = abs(hilbert(channels,axis=0))
        for label,delay in (("out",y),("echo",2*end-y)):
            centre = t0+ng*delay
            selected = abs(t-centre)<=6
            k = int(np.argmax(np.where(selected,envelope[:,1-side],-1)))
            gate = dict(side=("east","west")[side],y_um=y,wall_um=end,gate=label,centre_um_c=centre,
                        opposite_peak_um_c=float(t[k]),opposite_peak=float(envelope[k,1-side]),bands=[])
            for wave in fit.WAVES:
                a = fit.window(t,centre,6,wave)/fit.incident(ref,wave)
                field = np.tensordot(a,v,axes=1)
                flux = sign*float(fit.flux(field,1/m))
                # Independent real component expansion of the time-windowed complex Poynting product.
                alt = sign*sum(np.vdot(field[b],field[e]).real*c for e,b,c in ((0,3,1),(1,2,-1)))/(2*m*m)
                np.testing.assert_allclose(alt,flux,rtol=1e-12,atol=1e-18)
                modes = a@channels
                np.testing.assert_allclose(modes,dual@field.ravel(),rtol=1e-10,atol=1e-14)
                # The straight control has both buses. Its upper bus crosses the
                # inner probe. Retain unsubtracted flux and background scale too.
                background = np.tensordot(a,ref["cuts"][:,9+i].astype(float),axes=1)
                raw = field+background
                gate["bands"].append(dict(outward_flux=flux,inward=flux<0,
                    raw_outward_flux=sign*float(fit.flux(raw,1/m)),
                    straight_relative_norm=float(np.linalg.norm(background)/np.linalg.norm(raw)),
                    opposite_share=bend.wrong_fraction(modes,side),modal_ri=bend.encode(modes)))
            result.append(gate)
    return result


def triplet(field, dual, dx, sign):
    direct = float(fit.flux(field[1],dx))
    modes = dual@field[1].ravel()
    modal = float(abs(modes[0])**2-abs(modes[1])**2)
    orders = [fit.fit_fields(field,dx,k) for k in fit.ORDERS]
    direction = 1-2*sign
    for o in orders:
        o["net_sign_ok"]=bool(sum(o["signed_flux"])*direction>0)
    checks = [o["check"] and o["sign_consistent"] and o["net_sign_ok"] for o in orders]
    return dict(net=direct,modal=modal,orders=orders,passed=bool(direct*direction>0 and modal*direction>0 and all(checks)))


def passage(raw, geometry, index, centre, ng, dual):
    from scipy.signal import hilbert
    m = geometry["open"]["resolution"]
    t = raw["straight"]["time_um_c"]
    region = slice(index*3,index*3+3)
    sign = int(index!=0)
    pairs = (("open","straight"),("long-open","long-straight"),("loaded","straight"))
    vectors, signals, clear = [], [], []
    for role,ref in pairs:
        v = raw[role]["cuts"][:,region].astype(float)-raw[ref]["cuts"][:,region]
        vectors.append(v)
        signals.append(v[:,1].reshape(len(t),-1)@dual.T)
        if role!="loaded":
            xyz = raw[role]["xyz_grid"][region]
            clear.append([guard(geometry[role],a,ng) for a in (xyz[1:2],xyz)])
    envelopes = [abs(hilbert(s[:,sign])) for s in signals]
    tests = ((0,2),(1,2),(1,0))
    packets=[]
    for h,d in WINDOWS:
        mask = abs(t-centre-d)<=h
        scored = [bend.packet(t,p,centre,h,d) for p in envelopes]
        eligible = [p["isolated"] and (i==2 or min(clear[i])>h+d) for i,p in enumerate(scored)]
        trace = [float(np.linalg.norm((signals[a]-signals[b])[mask,sign])/np.linalg.norm(signals[b][mask,sign])) for a,b in tests]
        packets.append(dict(pulses=scored,eligible=eligible,trace=trace))
    bands = []
    for wave in fit.WAVES:
        w = np.stack([fit.window(t,centre+d,h,wave) for h,d in WINDOWS])
        spectra=[]
        for v,(_,ref) in zip(vectors,pairs,strict=True):
            flat=(w/fit.incident(raw[ref],wave))@v.reshape(len(t),-1)
            spectra.append(flat.reshape(len(w),*v.shape[1:]))
        rows=[]
        for k,p in enumerate(packets):
            phasors=[s[k] for s in spectra]
            modes=[dual@f[1].ravel() for f in phasors]
            controls=[triplet(f,dual,1/m,sign) for f in phasors[:2]]
            results=[]
            for i,(a,b) in enumerate(tests):
                test=original.against_loaded(phasors[a],phasors[b][1],modes[a],modes[b],p["trace"][i],1/m,sign)
                eligible=p["eligible"][a] and p["eligible"][b]
                passed=test["numerical_pass"] and controls[a]["passed"] and (b==2 or controls[b]["passed"])
                results.append(dict(**test,joint_pass=bool(passed) if eligible else None))
            rows.append(dict(controls=controls,comparisons=results))
        bands.append(rows)
    return dict(angle=run.SITES[index],centre_um_c=centre,guard_um_c=clear,packets=packets,bands=bands)


def analyze(data,m):
    stages,raw={},{}
    for role in run.ROLES:
        stages[role],raw[role]=stage(data,m,role)
    if len({v["performance"]["acquisition_id"] for v in stages.values()})!=len(stages):
        raise ValueError("Duplicate acquisition")
    base = raw["straight"]
    dual = fit.weights(fit.basis(base),1/m)
    seam = stages["open"]["geometry"]["shape"][1]//2
    geometry = {k:dict(v["geometry"],seam_index=seam) for k,v in stages.items()}
    old=run.junction.validate(run.ROOT/"datasets/ring-junction",m,"forward")
    for key,row in stages.items():
        if row["source"]!=old["source"] or row["launch_sha256"]!=old["launch_sha256"]:
            raise ValueError("Changed impressed field")
        np.testing.assert_array_equal(raw[key]["time_um_c"],base["time_um_c"])
        np.testing.assert_array_equal(raw[key]["xyz_grid"][:13],base["xyz_grid"][:13])
        np.testing.assert_array_equal(fit.basis(raw[key]),fit.basis(base))
    if stages["open"]["operator"]!=old["operator"] or stages["open"]["material_sha256"]!=old["material_sha256"]:
        raise ValueError("Parent junction changed")
    clock, = (r for r in json.loads(gzip.decompress(fit.TIMES.read_bytes()))["meshes"] if r["mesh"]==m)
    origin = clock["physical_arrival_centers_um_over_c"][0]-(6/.14-6/run.bend.WIDTH)
    ng=clock["group_index_from_straight"]
    seam_time=origin+ng*3.1*np.pi/2
    checks,probes=[],[]
    for role,ref in (("open","straight"),("long-open","long-straight")):
        checks.append(original.straight(raw[ref],dual,1/m,False))
        probes.append(arm_probes(raw[role]["cuts"],raw[ref],geometry[role],seam_time,ng,dual))
    results=[passage(raw,geometry,i,origin+ng*3.1*np.pi*a,ng,dual) for i,a in enumerate((.5,.5,.375))]
    return dict(mesh=m,stages=list(stages.values()),through=checks,probes=probes,passages=results)


def excluded_attempts(data):
    """Keep real GPU timings and provenance for completed runs missing board samples."""
    previous = data/"telemetry-timeouts"
    for path in sorted(previous.glob("*.telemetry.json")):
        event = json.loads(path.read_bytes())
        stem = path.name.rsplit("-",1)[0]
        resolution,role = stem.split("-",1)
        receipt = previous/(stem+".json")
        log = path.with_suffix("").with_suffix(".log")
        if (not event["errors"] or not all("timed out" in err for err in event["errors"])
                or event["returncode"]!=0 or sha(receipt)!=event["stage_sha256"]):
            raise ValueError("Unexpected excluded attempt")
        original_run = run.validate(previous,int(resolution[1:]),role)
        fields = original_run["fields_sha256"]
        yield dict(stage=stem+"-excluded",reason="incomplete GPU telemetry",
                   telemetry_timeouts=len(event["errors"]),telemetry_sha256=sha(path),
                   board_peak_mib=max(q[1] for q in event["samples"]),
                   log_sha256=sha(log),cuda_allocation_failures=log.read_bytes().count(b"CUDA_ERROR_OUT_OF_MEMORY"),
                   receipt_sha256=sha(receipt),worker_wall_seconds=event["wall_s"],
                   fields_sha256=fields,matched_repeat=fields==sha(data/(stem+".npz")),
                   performance=original_run["performance"])


def report(data,meshes=(24,28)):
    return dict(protocol_sha256=sha(run.PROTOCOL),reducer_sha256=sha(__file__),timing_sha256=sha(fit.TIMES),
                angular_orders=fit.ORDERS,wave_um=fit.WAVES,windows=WINDOWS,excluded=list(excluded_attempts(data)),
                order=["open","long-open","loaded"],comparisons=["open vs loaded","long-open vs loaded","long-open vs open"],
                records=[analyze(data,m) for m in meshes])


def publish(result):
    """Keep every gate decision, with order-level numerical fits in the local full report."""
    public=fit.public_view(result)
    public["excluded"]=result["excluded"]
    public["order_flags"]=["check","sign_consistent","net_sign_ok"]
    for view,row in zip(public["records"],result["records"],strict=True):
        view["stages"]=row["stages"]
        for cut in view["passages"]:
            for band in cut["bands"]:
                for window in band:
                    for control in window["controls"]:
                        control["orders"]=[[item[k] for k in public["order_flags"]] for item in control["orders"]]
                    for test in window["comparisons"]:
                        del test["modal_ri"]
    return public


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=report(args.data)
    full=original.encode(result)
    path=args.data/"full.json.gz"
    if path.exists() and path.read_bytes()!=full:
        raise ValueError("Existing reduction differs")
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(full)
    public=publish(result)
    public.update(full_sha256=sha(path),rounding="8 significant digits after decisions")
    with args.output.open("xb") as f:
        f.write(original.encode(public))
