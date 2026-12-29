"""Independent finite-volume replay and unwrapped 19 um rail comparisons."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.measure_conforming_rail import PLAN, OP, cases, digest, measure
from scripts.propagate_rail import geometry
from scripts import split_rail
from scripts.review_rail_offset import invert


def clip(x, centre, size):
    return np.maximum(0, np.diff(np.clip(x, centre-size/2, centre+size/2)))


def check(raw, args, f):
    layers, width, box, q, k = args
    y, z, e = [raw[key] for key in ("y", "z", "E")]
    m, n = len(y)-1, len(z)-1
    yc, zc = (a[:-1]*.5+a[1:]*.5 for a in (y, z))
    xc, u, v = np.split(e, [(m-1)*(n-1), (2*m-1)*(n-1)])
    x, u, v = xc.reshape(m-1, n-1), u.reshape(m, n-1), v.reshape(m-1, n)
    dy, dz = np.diff(y)[:, None], np.diff(z)
    if (not (np.isfinite(f) and min(dy.min(), dz.min(), f)>0)
            or not np.isfinite(e).all() or not np.any(e) or e.dtype!=np.float64):
        raise ValueError("Nonphysical samples")
    a, b = 1.25, q/48
    if width:
        for axis, c, w, s in zip((y, z), (a, b), (width, .25), box):
            if not all(t in axis for t in (-s/2, c-w/2, c+w/2, s/2)):
                raise ValueError("Missing wall or interface")
    # Rebuild both curls using differences and face integrals, without the
    # sparse eigenoperator. Integrate permittivity by clipping each dual cell.
    beta, omega = 2*np.pi*k, 2*np.pi*f
    X, U, V = np.pad(x, 1), np.pad(u, ((0, 0), (1, 1))), np.pad(v, ((1, 1), (0, 0)))
    cx = (np.diff(V, axis=0)/dy-np.diff(U)/dz)*dy*dz
    cy = (np.diff(X[1:-1])/dz-beta*v)*np.diff(yc)[:, None]*dz
    cz = (beta*u-np.diff(X[:, 1:-1], axis=0)/dy)*dy*np.diff(zc)
    curl = (-np.diff(cy/dz)+np.diff(cz/dy, axis=0),
            np.diff(cx/dz)+beta*cz, -np.diff(cx/dy, axis=0)-beta*cy)
    error, norm, local = 0., 0., []
    for field, action, j, l in zip((x,u,v), curl, (yc,y,yc), (zc,zc,z)):
        area = np.outer(np.diff(j), np.diff(l))
        core = np.outer(clip(j,a,width), clip(l,b,.25)) if width else area
        weight = 3.48**2*core + 1.45**2*(area-core)
        error += np.sum((action/omega**2-weight*field)**2/weight)
        norm += np.sum(weight*field**2)
        local.append(np.sum(field**2*np.outer(clip(j,a,1.5), clip(l,b,1))))
    residual = float(np.sqrt(error/norm))
    flux = float(((u*cz).sum()-(v*cy).sum())/(2*omega))
    metrics = dict(residual=residual, flux=flux)
    ok = residual <= 1e-8 and flux > 0
    if width is None:
        h = box[1]/(2*layers)
        exact = np.hypot(k, .5/box[1])/3.48
        fd = np.hypot(k, np.sin(np.pi*h/(2*box[1]))/(np.pi*h))/3.48
        metrics.update(discrete=abs(f-fd), continuum=abs(f-exact))
        ok = ok and abs(f-fd) <= 1e-10 and abs(f-exact) <= 2e-5
    else:
        line = [np.interp(b,z,row) for row in U]
        centre, p, r, j, l = np.interp(a+np.array([0,.125,-.125,.75,-.75]),yc,line)
        even, exterior = abs(p-r)/max(abs(p),abs(r)), max(abs(j),abs(l))/abs(centre)
        ey = local[1]/sum(local)
        metrics.update(Ey=ey, asymmetry=even, exterior=exterior)
        ok = ok and ey >= .65 and even <= .06 and exterior <= .2
    return dict(metrics, passed=bool(ok))


def reference(rows, width):
    n = [r["neff"] for r in rows]
    good = all(abs(r["core_area_um2"]-.25*width) <= 1e-12 and r["quasi_te_fraction"] >= .8
               and 1.45 < r["neff"] < 3.48 and r["element_order"] == 2 for r in rows)
    return n[-1] if good and max(n)-min(n) <= .0005 else None


def phases(index, ref, wave):
    tests = defaultdict(list)
    def add(name, value):
        tests[name].append(float(2*np.pi*19*value/wave))
    for n in index:
        add("FEM", n-ref)
    grid = np.asarray(index).reshape(3,2,4)
    for row in grid.reshape(-1,4):
        add("span", np.ptp(row))
        add("quarters", row[3]-row[1])
    for axis, name in enumerate(("mesh", "box")):
        for v in np.diff(grid, axis=axis).ravel():
            add(name, v)
    return tests


def bounds(rows):
    return {k: [min(v), max(v)] for k,v in rows.items()}


def review(root, moving=None):
    plan, groups = cases()
    records, references, curves, fresh = {}, defaultdict(list), defaultdict(list), []
    limits, passed, results = defaultdict(list), [], []
    for kind, group in groups.items():
        for i, args in enumerate(group):
            split = moving is not None and kind == "b" and i>=3
            key = f"s{i}" if split else f"{kind}{i}"
            read = split_rail.measure if split else measure
            rec = records[key] = read(root, key, args)
            if split or moving is None:
                fresh.append(rec)
            if kind == "f":
                if [rec["cells_over_height"],rec["span_um"],rec["flipped_diagonal"]]!=args[2]:
                    raise ValueError("FEM geometry mismatch "+key)
                references[args[:2]].append(rec)
                continue
            with np.load(root/(key+".npz")) as raw:
                mesh = split_rail.geometry if split else geometry
                y, z, eps = mesh(*args[:4])
                if (not np.array_equal(y, raw["y"]) or not np.array_equal(z,raw["z"])
                        or raw["E"].size != rec["dofs"] or eps.size != rec["cells"]):
                    raise ValueError("Mesh changed "+key)
                row = check(raw, args, rec["frequency"])
            passed.append(row.pop("passed"))
            for name,v in row.items():
                limits[name].append(v)
            m,w,box,q,k = args
            if w:
                curves[m,w,box[0],q].append(rec["frequency"])
    all_tests = defaultdict(list)
    for (w,wave), rows in references.items():
        ref = reference(rows,w)
        inv = [invert(f,plan["k_cycles_per_um"],wave,.00065)
               for (_,width,_,_),f in curves.items() if width == w]
        valid = all(passed) and ref is not None and all(t["interpolation"] for t in inv)
        indices = [t["index"] for t in inv]
        checks = phases(indices,ref,wave) if valid else {}
        if valid and moving is not None and moving["passed"]:
            base = moving["bands"][len(results)]
            if (w,wave)!=(base["width"],base["wave"]):
                raise ValueError("Incorrect phase reference")
            checks["split_minus_moving"] = (2*np.pi*19/wave*(np.array(indices)-base["indices"])).tolist()
        for name,values in checks.items():
            all_tests[name].extend(values)
        results.append(dict(width=w, wave=wave, fem=[r["neff"] for r in rows], indices=indices,
                            brackets=sum(t["bracket"] for t in inv),
                            inversions=sum(bool(t["interpolation"]) for t in inv),
                            phase_rad=bounds(checks)))
    totals = {k: [sum(abs(x)<=.12 for x in v),len(v)] for k,v in all_tests.items()}
    ok = (all(passed) and len(all_tests["FEM"])==144 and all(a==b for a,b in totals.values()))
    if moving is not None:
        ok = ok and len(all_tests["split_minus_moving"]) == 144
    return dict(passed=ok, tests=totals, bands=results, inputs=bounds(limits),
                failed_fields=[i for i,v in enumerate(passed) if not v],
                frequencies=[r["frequency"] for r in records.values() if "frequency" in r],
                new_stages=len(fresh), summed_seconds=sum(r["seconds"] for r in fresh),
                peak_KiB=max(r["peak_KiB"] for r in fresh),
                acquisition=sha256("".join(r["sha256"] for r in records.values()).encode()).hexdigest(),
                protocol=digest(PLAN if moving is None else split_rail.SPLIT),
                operator=digest(OP), reviewer=digest(Path(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", action="store_true")
    a = p.parse_args()
    report = review(a.root)
    if a.split:
        report = review(a.root,report)
    data = json.dumps(report,allow_nan=False,sort_keys=True,separators=(",",":"))
    with a.output.open("xb") as stream:
        stream.write(gzip.compress((data+"\n").encode(),mtime=0))
    print(report["passed"], report["tests"], report["failed_fields"])
