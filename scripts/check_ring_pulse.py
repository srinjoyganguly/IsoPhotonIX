"""Replay sampled pulse transport. Run python -m scripts.check_ring_pulse datasets."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

RULE = Path("docs/verification/ring-pulse-protocol.json")
BOX = RULE.with_name("ring-box.json.gz")
OUTPUT = RULE.with_name("ring-pulse.json.gz")
ROLES = ("straight", "open", "loaded", "long-straight", "long-open")
FACES = ("-x", "+x", "-y", "+y", "-z", "+z", "wide", "narrow")
TIMES = ("D", "long_raw", "straight_shift", "long_matched", "repeat_straight",
         "repeat_open", "repeat_loaded", "repeat_matched")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-16, equal_nan=False)


def check_grid(xyz, axes, g, m):
    n = round(1.75*m)
    require(xyz.shape == (7,n,n,3), "Changed box dimensions")
    origin = np.array(g["shape"])/2 + [.5-3.1*m, 0, .5]
    directions = np.vstack([(-axis,axis) for axis in np.eye(3)])
    for i, (face, (u,v)) in enumerate(zip(xyz, axes, strict=True)):
        a,b = np.eye(3)[[u,v]]
        normal = directions[i if i<6 else 2]
        close(np.cross(a,b), normal)
        delta = np.arange(n)-(n-1)/2
        centre = face.mean((0,1))
        if i < 6:
            close(centre, origin+normal*n/2)
        else:
            require(abs((centre-origin)@normal)<1e-12 and max(abs(centre-origin))<=.5+1e-10,
                    "Displaced centre")
        close(face, centre + delta[:,None,None]*a + delta[:,None]*b)


def fields(root, case, box):
    m = case["mesh"]
    rows = {r["role"]:r for r in case["stages"]}
    g = rows["open"]["geometry"]
    tt = None
    arm, cube, repeats = [], [], []
    for directory, roles, save in (("ring-arm", ROLES, rows),
                                   ("ring-box", ROLES[:3], {x["role"]:x for x in box["stages"]})):
        for j, role in enumerate(roles):
            path = root/directory/f"r{m}-{role}.npz"
            row = save[role]
            require(sha(path.with_suffix(".json")) == row["receipt_sha256"]
                    and sha(path) == row["fields_sha256"], "Changed stage")
            meta = json.loads(path.with_suffix(".json").read_bytes())
            ny = g["shape"][1]+(3*m//4 if j>=3 else 0)
            expected = dict(g,shape=[g["shape"][0],ny,g["shape"][2]])
            require((meta["mesh"],meta["role"],meta["geometry"]) == (m,role,expected)
                    and meta["source"] == rows["open"]["source"], "Changed experiment")
            with np.load(path) as f:
                for k,digest in meta["source"].items():
                    require(hashlib.sha256(f[k].tobytes()).hexdigest()==digest,"Changed launch")
                xyz, t, a = f["xyz_grid"], f["time_um_c"], f["cuts"]
                if tt is None:
                    tt, west = t, xyz[4]
                    step = .99/(m*np.sqrt(3))
                    close(tt, np.arange(1,len(t)+1)*int(.2/step)*step)
                np.testing.assert_array_equal(t,tt)
                require(a.shape == (len(t),len(xyz),4,*xyz.shape[1:3]) and a.dtype==np.float32
                        and np.isfinite(a).all(), "Invalid real fields")
                if directory=="ring-arm":
                    close(xyz[4],west)
                    arm.append(a[:,4].copy())
                else:
                    check_grid(xyz,f["axes"],g,m)
                    (x,y),(z,w) = box["crop"]
                    idx = np.s_[:,6,:,x:y,z:w]
                    np.testing.assert_allclose(xyz[6,x:y,z:w],west,atol=1e-12,rtol=0)
                    diff = a[idx].astype(float)-arm[j]
                    repeats.append(diff)
                    require(np.linalg.norm(diff)<=1e-6*np.linalg.norm(arm[j]),"Crop mismatch")
                    cube.append(a)
                del a
    return g, tt, arm, repeats, cube, idx


def weights(t, centre, windows):
    half, shift = np.asarray(windows).T[:,:,None]
    tau = abs(t-centre-shift)/half
    return np.cos(np.pi/2*np.clip((tau-.65)/.35,0,1))**2 * (tau<1)


def flux(a,b):
    """Instantaneous integrated E(a) x H(b) along the oriented normal, before area."""
    # Resolve tiny raw-minus-matched interference before returning to binary64.
    def dot(i,j):
        return np.einsum("ti,ti->t",a[:,i],b[:,j],dtype=np.longdouble)
    return dot(0,3)-dot(1,2)


def spectral(a,w):
    """All real FFT bins. Handle even, odd and DC weights without phasor factors."""
    mask = w>0
    n = int(mask.sum())
    f = np.fft.rfft(a[mask]*w[mask,None,None],axis=0)
    q = np.einsum("ti,ti->t",f[:,0],f[:,3].conj()) - np.einsum("ti,ti->t",f[:,1],f[:,2].conj())
    return (q.real.sum()+q[1:(n+1)//2].real.sum())/n


def transport(arrays, w, dt, m, verify):
    ref, a, b = [x.astype(float).reshape(len(x),4,-1) for x in arrays]
    raw = flux(b,b)-flux(a,a)
    a -= ref
    b -= ref
    d = b-a
    qa,qb,qd = flux(a,a),flux(b,b),flux(d,d)
    ad,da = flux(a,d),flux(d,a)
    close(qb-qa,qd+ad+da)
    close(raw-(qb-qa),flux(ref,d)+flux(d,ref))
    series = np.stack((qa,qb,qd,ad,da,raw),axis=1).astype(float)*dt/(m*m)
    values = (w*w)@series
    for j in verify:
        close(values[j,:3],[spectral(x,w[j])*dt/(m*m) for x in (a,b,d)])
    return values,series


def first(t, magnitude, cut):
    hits = magnitude>cut
    valid = np.flatnonzero(hits[:-2]&hits[1:-1]&hits[2:])
    return float(t[valid[0]]) if valid.size else None


def vacuum(g,m):
    # +y location only. Include one-cell allowances towards each leg, from t=0.
    ny = g["shape"][1]
    layer = ny-g["pml"]-1
    source = g["ports"][0][1]+2*g["half_ap"]+1
    return ((layer-source)+(layer-(ny/2+1)))/m


def timing(t, centre, arm, repeats, w):
    region = abs(t-centre)<=22
    ref, opened, loaded, far_ref, far = [f.astype(float) for f in arm]
    def norms(x):
        a = x.reshape(len(t),2,-1)
        return np.einsum("tki,tki->tk",a,a)
    scale = norms(loaded-ref)[region].sum(axis=0)
    require(np.all(scale>0),"Undefined balanced norm")
    def power(x):
        return .5*(norms(x)/scale).sum(axis=1)
    data = np.stack([power(x) for x in (
        loaded-opened,far-opened,far_ref-ref,(far-far_ref)-(opened-ref),
        *repeats,repeats[1]-repeats[0])],axis=1)
    peak = data[region,0].max()
    integrated = (w*w)@data
    require(peak>0 and np.all(integrated[:,0]>0),"Undefined field reference")
    arrivals = [[first(t,x,peak*p*p) for p in (.01,.1,.5)] for x in data.T]
    return arrivals, np.sqrt(integrated/integrated[:,:1]), np.sqrt(data.max(axis=0)/peak)


def analyze(root,case,box,windows):
    west, = [p for p in case["passages"] if p["angle"]==180]
    centre = west["centre_um_c"]
    m = case["mesh"]
    require((m,centre)==(box["mesh"],box["centre_um_c"]),"Changed west clock")
    g,t,arm,repeats,cube,idx = fields(root,case,box)
    guard = centre+west["guard_um_c"][0][0]
    w = weights(t,centre,windows)
    arrivals, ratios, peaks = timing(t,centre,arm,repeats,w)
    del arm,repeats
    fluxes, traces = [], []
    for i in range(len(FACES)):
        samples = [a[:,i] if i<7 else a[idx] for a in cube]
        values,series = transport(samples,w,t[0],m,range(len(w)) if i>=6 else [4])
        fluxes.append(values)
        traces.append(series)
    # Closed surface omits both centre receivers.
    net = np.sum(traces[:6],axis=0)
    cumulative = np.vstack([np.zeros(6),np.cumsum(net,axis=0)])
    rows = []
    for j,(h,d) in enumerate(windows):
        status = ""
        for band, tests in enumerate(west["bands"]):
            decisions = [s["joint_pass"] for s in tests[j]["comparisons"]]
            prior = box["rows"][band*len(w)+j]
            require(prior["joint_pass"] is decisions[0] and prior["eligible"]==(decisions[0] is not None),
                    "Original decision changed")
            status += "".join({None:"-",True:"P",False:"F"}[q] for q in decisions)
        values = np.asarray(fluxes)[:,j]
        opened,loaded = values[6:,:2].T
        require((loaded!=0).all(),"Vanishing transport denominator")
        edges = [centre+d-h,centre+d+h]
        rows.append(dict(status=status,change=((loaded-opened)/abs(loaded)).tolist(),
                         movement=ratios[j].tolist(),flux=values.tolist(),
                         cumulative=cumulative[np.searchsorted(t,edges,side="right")].tolist()))
    return dict(mesh=m,centre=centre,vacuum=vacuum(g,m),guide=guard,
                arrival=arrivals,peak=peaks.tolist(),rows=rows)


def summary(record):
    report = {k:v for k,v in record.items() if k!="rows"}
    rows = record["rows"]
    selected = [r for r in rows if r["status"][0]!="-"]
    require(selected and all((r["status"][0]=="-")==(r["status"][3]=="-") for r in rows),
            "Unexpected eligibility")
    bounds = np.asarray([r["change"] for r in selected])
    pulse = np.asarray([r["flux"][6:] for r in selected])
    scale = abs(pulse[:,:,1,None])
    # The same loaded denominator keeps even a zero change interpretable.
    portions = np.stack((pulse[:,:,2],pulse[:,:,3:5].sum(axis=2),pulse[:,:,5]),axis=2)/scale
    close(portions[:,:,:2].sum(axis=2),bounds)
    # Triangle inequality in the same balanced norm. Alter only the absorber distance.
    retained = 1-max(r["movement"][3] for r in selected)
    report.update(status="".join(r["status"] for r in rows),eligible=len(selected),
                  eligible_parts=portions.tolist(),retained_lower_bound=max(0.,retained),
                  eligible_ranges=np.stack([bounds.min(axis=0),bounds.max(axis=0)]).T.tolist(),
                  over_5pct_positive=(bounds>.05).sum(axis=0).tolist(),
                  change=[r["change"] for r in rows],
                  moved_relative=[[r["movement"][i] for i in (1,2,3)] for r in rows],fixed=rows[4])
    return report


def encode(obj):
    return gzip.compress(json.dumps(obj,allow_nan=False,separators=(",",":")).encode(),mtime=0)


def write(path,blob):
    if not path.exists():
        with path.open("xb") as f:
            f.write(blob)
    require(path.read_bytes()==blob,"Changed result")


def report(root, full):
    rule = json.loads(RULE.read_bytes())
    parent = root/"ring-arm/full.json.gz"
    require(sha(parent)==rule["arm"] and sha(BOX)==rule["box"],"Changed input")
    arm,box = [json.loads(gzip.decompress(p.read_bytes())) for p in (parent,BOX)]
    windows = arm["windows"]
    require(windows==box["windows"] and len(windows)==18 and windows[4]==[17,0]
            and arm["wave_um"]==box["wave_um"] and box["arm_sha256"]==rule["arm"]
            and [r["mesh"] for r in box["records"]]==[24,28],"Changed parent")
    rows = [analyze(root,a,b,windows) for a,b in zip(arm["records"],box["records"],strict=True)]
    packed = [summary(r) for r in rows]
    def resolved(r,j):
        crossing = r["arrival"][j][1]
        return (crossing is not None and crossing<r["guide"]
                and all(x[0] is None for x in r["arrival"][4:]))
    full.parent.mkdir(exist_ok=True)
    write(full,encode(rows))
    return dict(protocol=sha(RULE),script=sha(__file__),full=sha(full),windows=windows,
                wave_um=arm["wave_um"],time_unit="um/c",times=TIMES,faces=FACES,
                notice="Pulse integral of sampled signed flux in native launch units. No qualification change.",
                channels="Matched open, loaded, D self, E(open) H(D), E(D) H(open), raw loaded-open. D=loaded-open.",
                cumulative="Untapered sum over six outward faces from start through left and right edge.",
                timing="First of three samples above 1%,10%,50% of peak D within centre +/-22. Peak column is full-record max relative to that reference. Long minus original. Repeat is box minus arm.",
                moved_relative="Balanced norm divided by D in each window, raw open, straight only, matched open.",
                centres="Wide then narrow, (matched loaded - matched open) over absolute matched loaded.",
                parts="Eligible windows only, wide then narrow. D self, summed interference, raw change, all over absolute matched loaded.",
                retained="Lower bound on matched loaded vs extended discrepancy relative to D across eligible windows. E and H scaled separately by loaded norms over centre +/-22. No transfer to spectral gates.",
                fixed="17/0 regardless of eligibility. Flux rows follow faces. Movement follows times.",
                status="Window then wavelength then open to loaded, long to loaded, long to open. P pass, F fail, - ineligible.",
                persistent=[all(r["eligible"]==r["over_5pct_positive"][i] for r in packed) for i in (0,1)],
                pre_guard_raw_matched=[all(resolved(r,j) for r in packed) for j in (1,3)],records=packed)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    root = p.parse_args().root
    result = report(root,root/"ring-pulse/full.json.gz")
    write(OUTPUT,encode(result))
    for r in result["records"]:
        print(r["mesh"],r["eligible_ranges"],r["over_5pct_positive"],r["arrival"])
