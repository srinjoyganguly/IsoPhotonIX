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
    rows={}
    for key in ("unchanged_40","unchanged_30"):
        if u["predictions"][key]!=v["predictions"][key]:
            raise ValueError("Different endpoints")
        rows[key[-2:]]=components(u["predictions"][key])
    rows["35"]=components(a["held_out"]["spectrum"]["s11"])
    rows["split"]=components(b["split"]["spectrum"]["s11"])
    return rows,{"40":np.zeros(5),"30":u["phase30"],"35":u["phase35"],"split":v["phase_split"]}


def evaluate():
    r,phi=controls()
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


if __name__=="__main__":
    for key,pair in evaluate().items():
        print(*key,pair)
