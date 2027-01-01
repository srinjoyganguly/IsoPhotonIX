"""Can independent straight-guide aperture fractions predict the missing signed flux?"""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scripts import tails_mat01 as t

p,a,l,f = t.p,t.a,t.l,t.f
q = p.q


def modal(root,r,b,k,grid):
    import meep as mp
    from meep import mpb
    if [f.sha(mpb._mpb.__file__),f.sha(mpb.solver.__file__)]!=l.registration()["mpb"]:
        raise ValueError("MPB identity")
    index = l.CASES.index((r,4,b,k/100))
    y,z,u,info,h = l.load(root,index)
    np.testing.assert_array_equal(grid[0]-a.Y,y)
    np.testing.assert_array_equal(grid[1],z)
    v = mp.Vector3
    count = 2*r
    core = mp.Block(size=v(mp.inf,.5,.25),material=mp.Medium(index=3.48))
    ms = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=v(0,5,6)),resolution=count,
            geometry=[core],default_material=mp.Medium(index=1.44),k_points=[v(info[0]*k/100)],
            tolerance=1e-12,num_bands=1,mesh_size=5,deterministic=True)
    ms.run_parity(mp.EVEN_Z+(mp.EVEN_Y if b else mp.ODD_Y),False)
    vg = ms.compute_group_velocity_component(v(1))[0]
    e,hfield = [np.array(get(1,False)).reshape(5*count,6*count,3) for get in (ms.get_efield,ms.get_hfield)]
    full = np.cross(e,hfield.conj())[...,0].real.sum()/count**2
    aperture = ((u[0]*u[3].conj()-u[1]*u[2].conj()).real*grid[2]).sum()
    errors = [abs(ms.freqs[0]-info[2]),abs(full/vg-1),abs(full/info[1]-1)]
    return dict(raw=h,full=full,finite=aperture,ratio=aperture/full,errors=errors,
                passed=bool(full>0 and aperture>0 and np.all(np.array(errors)<=[1e-7,1e-5,1e-5])))


def sample(root,r,b,k):
    folder = root/f"r{r}-b{b}-{k}"
    path = folder/"run.json"
    rec = json.loads(path.read_bytes())
    expected = dict(t.key(r,b,k),pilots=t.verified(root),steps=240*r,data=f.sha(folder/"data.npz"))
    if any(rec[k]!=v for k,v in expected.items()) or len(rec["cpu"])!=1:
        raise ValueError("Different control")
    if rec["start"] or rec["resume"] is not None:
        matches = [h for h in folder.glob(f"{rec['start']}-*/state.json") if f.sha(h)==rec["resume"]]
        if len(matches)!=1:
            raise ValueError("Restart changed")
        info = json.loads(matches[0].read_bytes())
        if any(f.sha(matches[0].with_name(k))!=info["files"][k] for k in ("trace.npy","fields.h5")):
            raise ValueError("Prefix lost")
    with np.load(folder/"data.npz") as data:
        rows = data["rows"]
    if rows.shape!=(961,7) or not np.isfinite(rows).all():
        raise ValueError("Incomplete pulse")
    np.testing.assert_array_equal(rows[:,0],np.arange(961)/8)
    return f.sha(path),np.trapezoid(rows[:,1:],dx=.125,axis=0).reshape(2,3),rec["source"]


def pulse(straight,aperture,r,b,k,grid):
    receipt,power,source = sample(straight,r,b,k)
    wave = modal(aperture,r,b,k,grid)
    ratio = power[:,0]/power[:,2]
    checks = [np.all(power>0),source[1]>1.44 and source[2]>0,
              np.all(abs(power[:,1]/power[:,2]-1)<=.01),
              np.all(abs(power[0]/power[1]-1)<=.01),
              np.all(abs(wave["ratio"]/ratio-1)<=.05),wave["passed"]]
    return dict(receipt=receipt,power=power,source=source,modal=wave,ratio=ratio,checks=np.array(checks))


def reported(path,script):
    if f.sha(path)!=json.loads(a.PLAN.read_bytes())[script]:
        raise ValueError("Different pole report")
    return json.loads(gzip.decompress(path.read_bytes()))


def predict(eta,fraction,native):
    # Frequency x plane in eta per sector. Window x plane x frequency in the result.
    u = fraction[...,None]
    return native[...,None]*((1-u)/eta[0].T+u/eta[1].T)


def compare(estimates,r):
    tests = {}
    for label in ("flux","offset"):
        original = reported(a.PLAN.with_name(label+"-si30.json.gz"),label)
        poles = q.archived(label,original,r)
        tests[label] = q.decisions(estimates,poles).sum(axis=(0,2)).reshape(2,3)
    all_faces = np.array(original["meshes"][str(r)]["increments"]["total"])
    tests.update(face=abs(estimates/all_faces[:,None,None]-1),
                 plane=abs(estimates[:,0]/estimates[:,1]-1),
                 frequency=abs(estimates/estimates[:,:,:1]-1))
    good = (np.all(estimates>0) and np.all(tests["flux"]==24) and np.all(tests["offset"]==24)
            and np.all(tests["face"]<=.1) and np.all(tests["plane"]<=.05)
            and np.all(tests["frequency"]<=.05))
    return dict(estimates=estimates,passed=bool(good),**tests)


def analyse(straight,aperture,prior_file,parity_file):
    f.preflight()
    prior,parity = [json.loads(gzip.decompress(file.read_bytes())) for file in (prior_file,parity_file)]
    if (prior["code"]!=f.sha(q.__file__) or parity["code"]!=f.sha(p.__file__)
            or prior["registration"]!=a.PIN or parity["plan"]!=l.PIN):
        raise ValueError("Different reduction")
    controls,ratios,tests = [],[],[]
    for i,r in enumerate((24,32)):
        ap = prior[("coarse","fine")[i]]
        rec = parity["records"][i]
        if [ap["acquisitions"][case] for case in a.RING]!=[v["trace"] for v in rec["loads"]]:
            raise ValueError("Different traces")
        grid,_,_ = q.basis(aperture,r)
        control = [[pulse(straight,aperture,r,b,k,grid) for k in t.CARRIERS] for b in (0,1)]
        controls.append(control)
        ratio = np.array([[v["ratio"] for v in row] for row in control])
        ratios.append(ratio)
        native = np.diff(np.array(ap["rates"]),axis=0)[0,:,:,0]
        estimate = predict(ratio,np.array(rec["fraction"]),native)
        tests.append(compare(estimate,r))
    mesh = abs(ratios[0]/ratios[1]-1)
    change = abs(tests[0]["estimates"]/tests[1]["estimates"]-1)
    experimental = np.all(mesh<=.05) and all(np.all(v["checks"]) for d in controls for g in d for v in g)
    supported = experimental and np.all(change<=.1) and all(v["passed"] for v in tests)
    return dict(plan=t.PIN,code=f.sha(__file__),worker=f.sha(t.__file__),prior=f.sha(prior_file),
                parity=f.sha(parity_file),controls=controls,mesh=mesh,tests=tests,change=change,
                controls_pass=bool(experimental),prediction_pass=bool(supported),
                qualified=bool(supported and prior["passed"] and parity["passed"]))


if __name__=="__main__":
    results = analyse(*map(Path,sys.argv[1:5]))
    content = json.dumps(results,separators=(",",":"),allow_nan=False,default=lambda v:v.tolist())
    with Path(sys.argv[5]).open("xb") as out:
        out.write(gzip.compress(content.encode(),mtime=0))
