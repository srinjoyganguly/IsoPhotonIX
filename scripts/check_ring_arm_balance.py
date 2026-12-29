"""Reintegrate the three centre cuts and localise signed residual power."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

RULE = Path("docs/verification/ring-arm-balance-protocol.json")
WAVES = (1.55, 1.5500920771652973)
PAIRS = ((0, 2), (1, 2), (1, 0))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-13)


def fraction(x, width):
    return np.clip(width/2+.5-abs(x), 0., 1.)


def core(f, g, m, ny):
    """Coordinates are grid cells. The sample z and the core both include a half-cell shift."""
    z = f["z_um"]*m
    nz = g["shape"][2]
    check(f["xyz_grid"][1,0,:,2], z+nz/2)
    x, y = f["xyz_grid"][[1,4,7],:,0,:2].T
    check(np.hypot(x-g["shape"][0]/2-.5,y-ny/2),np.tile((3.1-f["u_um"])[:,None]*m,(1,3)))
    shift = g["vertical_center_shift_cells"]
    check(shift, .5)
    dz = np.arange(nz)+.5-nz/2-shift
    slab = fraction(dz, .18*m)
    oxide = np.clip(.5-.09*m-dz, 0., 1.)
    ez = 1/(slab/3.48**2+oxide/1.44**2+1-slab-oxide)
    profile = f["permittivity_cross_section"][2,round(ny/2-3.6*m)]
    np.testing.assert_allclose(profile, ez, rtol=1e-6, atol=0)
    area = np.outer(fraction(f["u_um"]*m, .4*m),fraction(z-shift, .18*m))
    check(area.sum()/m**2, .072)
    return area


def terms(p, q, m):
    return (p[[0,1]]*q[[3,2]].conj()).real*np.array([1.,-1.])[:,None,None]/(2*m*m)


def split(a, b, mask, m):
    """D = target b minus predictor a. Keep the two interference terms separate."""
    d = b-a
    local = terms(d,d,m)
    change = terms(b,b,m).sum()-terms(a,a,m).sum()
    cross = [terms(a,d,m).sum(), terms(d,a,m).sum()]
    check(change, local.sum()+sum(cross))
    norms = np.array([abs(d[:2])**2,abs(d[2:])**2])
    total = norms.sum(axis=(1,2,3))
    outside = (norms*(1-mask)).sum(axis=(1,2,3))
    rel = np.sqrt(np.mean(total/[(abs(b[:2])**2).sum(),(abs(b[2:])**2).sum()]))
    return [change,local.sum(),*cross,(local*mask).sum(),*local.sum(axis=(1,2)),
            *(x/y if y else None for x,y in zip(outside,total)),rel]


def load(folder, case, driver):
    m = case["mesh"]
    rows = {r["role"]:r for r in case["stages"]}
    ny = rows["open"]["geometry"]["shape"][1]
    cuts, ports = {}, {}
    for role in ("straight","open","loaded","long-straight","long-open"):
        r = rows[role]
        path = folder/f"r{m}-{role}.npz"
        if (r["identity"]["driver"] != driver or sha(path)!=r["fields_sha256"]
                or sha(path.with_suffix(".json"))!=r["receipt_sha256"]):
            raise ValueError("Changed stage or signed fields.")
        with np.load(path) as f:
            mask = core(f,r["geometry"],m,ny)
            check(np.rad2deg(f["theta"][[1,4,7]]), [0,180,202.5])
            if not cuts:
                t, original = f["time_um_c"], mask
            check(t, f["time_um_c"])
            check(mask, original)
            cuts[role] = f["cuts"][:,[1,4,7]]
            if "straight" in role:
                ports[role] = f["projections"][:,0,2:4,0]
    return t, cuts, ports, mask


def audit(folder, case, driver, windows):
    m = case["mesh"]
    t, cuts, ports, mask = load(folder,case,driver)
    width, shift = np.asarray(windows).T[:,:,None]
    roles = ("open","long-open","loaded")
    for i, cut in enumerate(case["passages"]):
        u = abs(t-(cut["centre_um_c"]+shift))/width
        taper = np.cos(.5*np.pi*np.clip((u-.65)/.35,0,1))**2
        for wave, band in zip(WAVES,cut["bands"],strict=True):
            phase = np.exp(2j*np.pi*t/wave)
            fields = {k:(taper*phase)@x[:,i].reshape(len(t),-1) for k,x in cuts.items()}
            raw, matched = [], []
            for role in roles:
                ref = "long-straight" if role=="long-open" else "straight"
                f = (wave-1.55)/.03
                incident = phase@((1-f)*ports[ref][:,0]+f*ports[ref][:,1])
                shape = (len(windows),4,*mask.shape)
                raw.append((fields[role]/incident).reshape(shape))
                matched.append(raw[-1]-(fields[ref]/incident).reshape(shape))
            for j,row in enumerate(band):
                entry = {}
                for key, source in (("raw",raw),("matched",matched)):
                    v = [x[j] for x in source]
                    entry[key] = dict(power=[terms(x,x,m).sum() for x in v],
                                      differences=[split(v[a],v[b],mask,m) for a,b in PAIRS])
                tests = row["comparisons"]
                powers = entry["matched"]["power"]
                check(powers,[c["net"] for c in row["controls"]]+[tests[0]["net"]])
                check([powers[b] for _,b in PAIRS],[c["net"] for c in tests])
                check([d[-1] for d in entry["matched"]["differences"]],[c["field_error"] for c in tests])
                entry["status"] = "".join({None:"-",False:"F",True:"P"}[c["joint_pass"]] for c in tests)
                yield dict(mesh=m,angle=cut["angle"],wave=wave,window=j,**entry)


def encode(obj):
    return gzip.compress(json.dumps(obj,allow_nan=False,separators=(",",":")).encode(),mtime=0)


def review(folder, parent, full, partial):
    rule = json.loads(RULE.read_bytes())
    data = json.loads(gzip.decompress(parent.read_bytes()))
    meshes = [24] if partial else [24,28]
    if (data["protocol_sha256"]!=rule["parent"] or data["wave_um"]!=list(WAVES)
            or [r["mesh"] for r in data["records"]]!=meshes or len(data["windows"])!=18
            or data["windows"][4]!=[17,0]):
        raise ValueError("Invalid parent reduction.")
    rows, summary = [], []
    for case in data["records"]:
        measured = list(audit(folder,case,rule["driver"],data["windows"]))
        rows.extend(measured)
        for angle in (0,180,202.5):
            part = [r for r in measured if r["angle"]==angle]
            if len(part)!=36:
                raise ValueError("Incomplete passage.")
            example = part[22]
            background = np.array([np.subtract(r["raw"]["power"],r["matched"]["power"]) for r in part])
            ranges = []
            for i in range(3):
                values = [r["matched"]["differences"][i][-3:] for r in part if r["status"][i]!="-"]
                ranges.append([[min(v),max(v)] if None not in v else None for v in zip(*values)])
            subset = [r["matched"]["differences"][0] for r in part if r["status"][0]!="-"]
            shares = [[d[j]/d[1] for d in subset if d[1]] for j in (4,6)]
            summary.append(dict(example=example, eligible_ranges=ranges, status="".join(r["status"] for r in part),
                                open_self_shares=[[min(x),max(x)] if x else None for x in shares],
                                max_abs_background_change=abs(background).max(axis=0).tolist()))
    blob = encode(rows)
    if not full.exists():
        with full.open("xb") as f:
            f.write(blob)
    if full.read_bytes()!=blob:
        raise ValueError("Different local replay.")
    return dict(protocol_sha256=sha(RULE),parent_sha256=sha(parent),full_sha256=sha(full),
                script_sha256=sha(Path(__file__)),cuts=len(rows),
                order=data["order"],comparisons=data["comparisons"],wave_um=WAVES,windows=data["windows"],
                differences="target minus predictor, self, Epred_HD, ED_Hpred, self_inside, EuHz, -EzHu, outside_E2, outside_H2, field_error",
                status="Wave then window then comparison. P pass, F fail, - ineligible.",
                ranges="Per comparison, matched outside E2, outside H2, field error. Empty if ineligible.",
                shares="Eligible open-to-loaded min/max inside and -EzHu divided by nonzero signed self.",
                summary=summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("folder","parent","full","summary"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    result=review(args.folder,args.parent,args.full,args.partial)
    with args.summary.open("xb") as f:
        # Keep the local calculations unrounded. Compress only the published display.
        def display(v):
            if isinstance(v, dict):
                return {k: display(x) for k, x in v.items()}
            if isinstance(v, list):
                return [display(x) for x in v]
            return float(f"{v:.8g}") if isinstance(v, float) else v
        result["summary"] = display(result["summary"])
        for row in result["summary"]:
            row["example"]["wave"] = WAVES[1]
        result["display"] = "Summary values rounded to 8 significant digits after decisions."
        f.write(encode(result))
