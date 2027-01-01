"""Compare thermal secants, complex amplitudes and powers without re-fitting."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from backend.thin_film import film_spectrum
from scripts import film_temperature_mat01 as worker, temperature_mat01 as t, soi_mat01 as s

f = worker.f


def spectrum(x, values, models):
    rows = []
    for i,v in enumerate(values):
        m = models[i] if models else dict(id="nk",model="tabulated-nk",name="SOI test",
            reference_wavelength_um=.8,source="10.1063/5.0276240",notes="Processed or predicted",
            wavelength_um=x.tolist(),n=v[:,0].tolist(),k=v[:,1].tolist())
        result = film_spectrum(dict(material=m,thickness_um=t.THICKNESS,incident_index=1.,
                                    substrate_index=t.NS,wavelengths_um=x.tolist()))
        section = []
        for w,(n,k),row in zip(x,v,result["samples"],strict=True):
            h = n+1j*k
            a = np.exp(2j*np.pi*h*t.THICKNESS/w)
            b = t.NS
            # Continuity of E and H at each face. Unknowns r, internal right/left, t.
            eq = [[1,-1,-1,0],[-1,-h,h,0],[0,a,1/a,-1],[0,h*a,-h/a,-b]]
            r,_,_,u = np.linalg.solve(eq,[-1,-1,0,0])
            np.testing.assert_allclose([r,u],[complex(*row[j]) for j in "rt"],atol=1e-12,rtol=0)
            section.append([row[j] for j in "RTA"]+[r,u])
        rows.append(section)
    return np.asarray(rows)


def native(root, x, r):
    folder = root/f"film{r}"
    file = folder/"run.json"
    pieces = [folder/f"{i}.npz" for i in range(6)]
    if json.loads(file.read_bytes()) != dict(plan=t.PIN,forecast=t.FROZEN,library=f.LIBRARY,r=r,
            worker=f.sha(worker.__file__),parts={p.name:f.sha(p) for p in pieces}):
        raise ValueError("Changed measurement")
    arrays = []
    for p in pieces:
        with np.load(p) as v:
            if int(v["steps"])!=256*r:
                raise ValueError("Incomplete run")
            arrays.append([*v["flux"],*v["field"]])
    p,q,e,u = np.asarray(arrays).transpose(1,0,2)
    p,q = p.real,q.real
    if min(p[0])<=0 or min(q[0])<=0 or not np.isfinite(arrays).all():
        raise ValueError("Incident power")
    R,T = -p[1:]/p[0],q[1:]/p[0]
    g = -2j*np.pi/x
    refl = (e[1:]/e[0]-1)*np.exp(2*g)
    tran = u[1:]/e[0]*np.exp(g*(1+(1-t.THICKNESS)*t.NS))
    return np.stack([R,T,1-R-T,refl,tran],axis=-1), f.sha(file)


def slopes(y, estimate, limit):
    a,b = [np.diff(v,axis=0)/10 for v in (y,estimate)]
    err = abs(a-b)
    valid = (err<=limit)&((abs(a)<=limit)|(err<=.15*abs(a)))
    return [valid.sum(),err.max(),"".join("+" if p else "-" for p in valid.ravel())]


def score(root, file):
    if f.sha(file)!=t.FROZEN:
        raise ValueError("Changed forecast")
    d = json.loads(file.read_bytes())
    x = np.array(d["wave"])
    obs = []
    hashes = []
    for i in range(5):
        w,v,h = t.table(root,i)
        np.testing.assert_array_equal(w,x)
        obs.append(v)
        hashes.append(h)
    obs = np.array(obs)
    R = spectrum(x,obs,None)[:,:,0].real
    tests = {}
    for name,row in d["series"].items():
        y = np.asarray(row)
        model = d.get({"shift":"shifted","blend":"models"}.get(name))
        v = spectrum(x,y,model)
        if name=="blend":
            goal = v
        checks = s.score(obs[1:4].reshape(-1,2),y[1:4].reshape(-1,2))
        checks["secants"] = [slopes(obs[:,:,i],y[:,:,i],tol) for i,tol in enumerate((1e-5,1e-6))]
        checks["secants"].append(slopes(R,v[:,:,0].real,1e-5))
        tests[name] = checks
    (coarse,h),(fine,k) = [native(root,x,r) for r in (250,500)]
    a,b = abs(coarse-goal),abs(fine-goal)
    return dict(protocol=t.PIN,forecast=t.FROZEN,files=hashes,checks=tests,measurements=[h,k],
                endpoints=d["endpoints"],eta=d["eta"],code=f.sha(__file__),
                maximum=[v.max((0,1)) for v in (a,b)],limit=(b<.002).sum((0,1)),
                improved=(b<a).sum((0,1)),joint=((b<.002)&(b<a)).sum((0,1)),
                secants=slopes(goal[:,:,0].real,fine[:,:,0].real,1e-5))


if __name__=="__main__":
    report = score(Path(sys.argv[1]),Path(sys.argv[2]))
    with Path(sys.argv[3]).open("xb") as out:
        out.write(gzip.compress(t.encode(report),mtime=0))
