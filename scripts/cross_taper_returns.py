"""Retrospective cross-calibration of signed returns. See finite-fiber-return-pairs.md."""
from itertools import combinations
from pathlib import Path

import numpy as np
from scripts.check_metric_echo import components, read

ROOT=Path("docs/verification")


def controls():
    a=read(ROOT/"finite-fiber-axial35.json.gz","b6f94bd12db2d0a185f2fbdf24fed5a9a9afcf722fdc66c8499720badaf6ea16")
    b=read(ROOT/"finite-fiber-split.json.gz","83a4051822f6b003bfeca4899d9cd30875ab35dafb4461f7d0ceed431f9d9454")
    u=read(ROOT/"finite-fiber-axial35-forecast.json",a["forecast"])
    v=read(ROOT/"finite-fiber-split-forecast.json",b["forecast"])
    if (u["phase30"]!=v["phase30"] or a["wavelength_um"]!=b["wavelength_um"] or
        not all(r["reflection"]["eligible"]==[True]*5 for r in (a,b))):
        raise ValueError("Incompatible spectra or masks")
    if a["wavelength_um"] != [1.5, 1.525, 1.55, 1.575, 1.6]:
        raise ValueError("Different wavelength grid")
    rows={}
    for key in ("unchanged_40","unchanged_30"):
        if u["predictions"][key]!=v["predictions"][key]:
            raise ValueError("Different endpoints")
        rows[key[-2:]]=components(u["predictions"][key])
    rows["35"]=components(a["held_out"]["spectrum"]["s11"])
    rows["split"]=components(b["split"]["spectrum"]["s11"])
    return rows,{"40":np.zeros(5),"30":u["phase30"],"35":u["phase35"],"split":v["phase_split"]},a,b


def evaluate():
    r,phi,_,_=controls()
    r={k:np.asarray(v) for k,v in r.items()}
    rows={}
    for i,j in combinations(r,2):
        pair={}
        for n in (1,2):
            z={k:np.exp(1j*n*np.asarray(p)) for k,p in phi.items()}
            if min(abs(z[i]-z[j]))<.5:
                break
            weights,errors=[],[]
            for k in r:
                if k in (i,j):
                    continue
                w=(z[k]-z[i])/(z[j]-z[i])
                estimate=r[i]+w*(r[j]-r[i])
                alt=[]
                for t in range(5):
                    p,q=np.linalg.solve([[1,z[j][t]],[1,z[i][t]]],[r[j][t],r[i][t]])
                    alt.append(p+q*z[k][t])
                np.testing.assert_allclose(estimate,alt,atol=1e-13,rtol=0)
                weights.extend(abs(w)+abs(1-w))
                errors.extend(abs(estimate-r[k]))
            pair[n]=dict(passed=int(np.count_nonzero(np.array(errors)<=.005)),
                         rms=float(np.linalg.norm(errors)/np.sqrt(10)),factor=float(max(weights)),
                         maximum=float(max(errors)))
        if len(pair)==2:
            rows[i,j]=pair
    return rows


def phase_checks():
    """Retrospective guide-phase envelope. No fitted rotation of a return."""
    values, forecast, uniform, split = controls()
    r = {k: np.asarray(x) for k, x in values.items()}
    phases = [{k: np.asarray(x) for k, x in forecast.items()}]
    for method, field in (("direct", "guide_phase_delta_rad"), ("common_20nm", "phase_delta_rad")):
        phi = {"40": np.zeros(5)}
        for name, data in (("35", uniform), ("split", split)):
            start, end = (data[path][method] for path in ("from40", "to30"))
            if any(row["phase_available"] != [True]*5 for row in (start, end)):
                raise ValueError("Missing guide phase")
            phi[name] = np.asarray(start[field])
            last = phi[name] + end[field]
            if "30" in phi:
                np.testing.assert_allclose(last, phi["30"], atol=1e-13, rtol=0)
            phi["30"] = last
        phases.append(phi)
    admitted = evaluate()
    for n in (1, 2):
        zs = [{k: np.exp(1j*n*x) for k, x in phi.items()} for phi in phases]
        z = zs[0]
        # Chord length is bounded by arc length, with a separate radius per grid and wavelength.
        d = {k: n*np.maximum(abs(phases[1][k]-p), abs(phases[2][k]-p)) for k,p in phases[0].items()}
        for i, j in admitted:
            sep = abs(z[j]-z[i]) - d[i] - d[j]
            if min(sep) <= 0:
                raise ValueError("Unbounded interpolation weights")
            for k in (key for key in r if key not in (i, j)):
                def weight(x):
                    return (x[k]-x[i])/(x[j]-x[i])
                w = weight(z)
                change = (d[k]+abs(w)*d[j]+abs(1-w)*d[i])/sep
                errors = np.array([abs(r[i]+weight(x)*(r[j]-r[i])-r[k]) for x in zs])
                radius = abs(r[j]-r[i])*change
                lower = np.maximum(0, errors[0]-radius)
                upper = errors[0]+radius
                delayed = (r[j]-r[i])/(z[j]-z[i])
                prompt = r[i]-delayed*z[i]
                circle = abs(abs(r[k]-prompt)-abs(delayed))
                yield n, i, j, k, errors, lower, upper, circle


if __name__=="__main__":
    for key,pair in evaluate().items():
        print(*key,pair)
    print("Transits, grids, nm, forecast, direct, common, lower, fixed-pair circle distance")
    for n,i,j,k,errors,lower,upper,circle in phase_checks():
        for t in np.flatnonzero(errors[0] > .005):
            print(n,i,j,k,1500+25*t,*(f"{x:.9f}" for x in (*errors[:,t],lower[t],circle[t])))
