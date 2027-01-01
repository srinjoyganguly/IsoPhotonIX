"""Translate the complete vacuum film relative to the lattice at fixed optical thickness."""
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scripts import refine_film_mat01 as m
f = m.f
PLAN = m.p.PLAN.with_name("shift-film-mat01-plan.json")
PIN = "b41c4bff14e1bfc4f17360331b6db904731060e8ea1583d8034ce77da737833f"
GRID = range(440,444)
PLACEMENT = (0.,.25,.5)


def amplitudes(wave,film,r,offset):
    # Forward recurrence in (E_j, E_{j-1}), retaining vacuum nodes on both sides.
    dt = .5/r
    k0 = 2*np.pi/wave
    u = 2*np.sin(.5*k0*dt)/dt
    beta = 2*np.arcsin(.5*u/r)
    chi = complex(film["epsilon_inf"]-1)
    for pole in film["poles"]:
        om = 2*np.pi*pole["resonance_per_um"]
        g = 2*np.pi*pole["gamma_per_um"]
        chi += pole["delta_epsilon"]/(1-(u*u+1j*g*np.sin(k0*dt)/dt)/om**2)
    n = int(np.ceil(.112*r+2))
    transfer = np.eye(2,dtype=complex)
    total = 0.
    for j in range(-n,n+1):
        lo,hi = max(j-.5,offset-.112*r),min(j+.5,offset+.112*r)
        fraction = max(0.,hi-lo)
        total += fraction
        step = np.array([[2-(u/r)**2*(1+fraction*chi),-1],[1,0]])
        transfer = step@transfer
    if abs(total-.224*r)>1e-12:
        raise ArithmeticError("Film fill")
    z = np.exp(1j*beta)
    matrix = np.column_stack((transfer@[1,z],[-z,-1]))
    reflection,transmission = np.linalg.solve(matrix,-transfer@[1,1/z])
    front = 1.5-.112+offset/r
    return [reflection*np.exp(2j*(beta*(1.5*r-n)-k0*front)),
            transmission*np.exp(1j*(k0*.224-2*beta*n))]


def forecast(root,folder):
    if f.sha(PLAN)!=PIN or json.loads(PLAN.read_bytes())["parent"]!=f.sha(m.__file__):
        raise ValueError("Registration")
    cfg,test = m.inputs(root,45)
    field = np.array([[[amplitudes(w,cfg["material"],r,v) for w in test["wave"]]
                     for v in PLACEMENT] for r in GRID]).transpose(0,1,3,2)
    first = [test["prediction"][r-test["steps"][0]] for r in GRID]
    np.testing.assert_allclose(field[:,0],first,rtol=0,atol=1e-10)
    folder.mkdir()
    data = folder/"forecast.npy"
    np.save(data,field)
    f.write(folder/"pin.json",dict(plan=PIN,code=f.sha(__file__),sha=f.sha(data)))
    errors = abs(m.p.observable(field)-m.p.observable(test["exact"]))
    print(f.sha(data),errors.max(axis=(2,3)),(errors<.002).sum(axis=(2,3)),flush=True)


def load(folder):
    file = folder/"forecast.npy"
    key = dict(plan=PIN,code=f.sha(__file__),sha=f.sha(file))
    if json.loads((folder/"pin.json").read_bytes())!=key or f.sha(PLAN)!=PIN:
        raise ValueError("Prediction changed")
    return np.load(file)


def run(root,folder,r,j):
    import meep as mp
    f.preflight()
    load(folder)
    if r not in GRID or j not in (1,2):
        raise ValueError("Registration")
    material = m.inputs(root,45)[0]["material"]
    path = folder/f"r{r}-{j}"
    path.mkdir()
    ref,flux = m.stage(material,r,None)
    with np.load(root/f"t45-r{r}/signals.npz") as data:
        for k in ref:
            np.testing.assert_array_equal(ref[k],data[k][0])
    @lru_cache(8)
    def medium(a):
        if a==0:
            return mp.air
        poles = [mp.LorentzianSusceptibility(frequency=p["resonance_per_um"],gamma=p["gamma_per_um"],
                 sigma=a*p["delta_epsilon"]) for p in material["poles"]]
        return mp.Medium(epsilon=1+a*(material["epsilon_inf"]-1),E_susceptibilities=poles)
    def fill(v):
        return medium(min(1.,max(0.,.5+.112*r-abs(v.z*r-PLACEMENT[j]))))
    v = mp.Vector3
    hi,lo = 1/.74251,1/.83784
    c,w = (hi+lo)/2,hi-lo
    src = mp.Source(mp.GaussianSource(c,fwidth=2*w,cutoff=6),mp.Ex,center=v(z=-2.25))
    sim = mp.Simulation(dimensions=1,resolution=r,Courant=.5,cell_size=v(z=8),sources=[src],
                        boundary_layers=[mp.PML(1)],default_material=fill,extra_materials=[medium(1.)],
                        eps_averaging=False)
    planes = [v(z=z) for z in (-1.5,1.5)]
    d = [sim.add_dft_fields([mp.Ex],c,w,9,center=x,size=v(),decimation_factor=1) for x in planes]
    g = [sim.add_flux(c,w,9,mp.FluxRegion(center=x,direction=mp.Z),decimation_factor=1) for x in planes]
    sim.load_minus_flux_data(g[0],flux)
    def sample():
        return np.array([[np.asarray(sim.get_dft_array(x,mp.Ex,i)).item() for i in range(8,-1,-1)] for x in d])
    sim.run(until_after_sources=240*.299792458)
    early = sample()
    sim.run(until=240*.299792458)
    if sim.timestep()!=ref["steps"] or sim.fields.dt!=.5/r:
        raise ValueError("Clock mismatch")
    out = path/"shift.npz"
    np.savez(out,early=early,late=sample(),power=np.array([mp.get_fluxes(x) for x in g])[:,::-1])
    f.write(path/"run.json",dict(r=r,j=j,sha=f.sha(out),code=f.sha(__file__)))
    sim.reset_meep()


def score(root,folder):
    _,test = m.inputs(root,45)
    prediction = load(folder)
    target = m.p.observable(test["exact"])
    cases = []
    for i,r in enumerate(GRID):
        m.signals(root,45,r,test["wave"])
        with np.load(root/f"t45-r{r}/signals.npz") as data:
            ref = {k:data[k][0] for k in ("early","late","power")}
        for j in (1,2):
            path = folder/f"r{r}-{j}"
            raw = path/"shift.npz"
            key = dict(r=r,j=j,sha=f.sha(raw),code=f.sha(__file__))
            if json.loads((path/"run.json").read_bytes())!=key:
                raise ValueError("Changed acquisition")
            with np.load(raw) as shifted:
                early,late,power = [np.array([ref[k],shifted[k]]) for k in ref]
            wave = test["wave"]
            u = abs(late[0])
            drift = (abs(late-early)/u).max((0,1))
            valid = (drift<=1e-5)&(u>1e-3*u.max(1)[:,None]).all(0)&(power[0]>0).all(0)
            obs = m.ratios(wave,late)
            nominal = abs(obs[0]-target[3])
            obs[0] *= np.exp(-4j*np.pi*PLACEMENT[j]/(r*wave))
            error = abs(m.p.observable(obs)-target)
            expected = abs(m.p.observable(prediction[i,j])-target)
            key.pop("code")
            cases.append(dict(key,valid=valid.sum(),maximum=error.max(),within=(error<.002).sum(),
                mismatch=((error<.002)!=(expected<.002)).sum(),yee=abs(obs-prediction[i,j]).max(),
                flux=abs(power[1]/power[0]*np.array([[-1],[1]])-abs(obs)**2).max(),
                nominal=nominal.max(),nominal_pass=(nominal<.002).sum()))
    return dict(plan=PIN,code=f.sha(__file__),prediction=f.sha(folder/"forecast.npy"),cases=cases)


if __name__=="__main__":
    root,folder = map(Path,sys.argv[1:3])
    action = sys.argv[3]
    if action=="forecast":
        forecast(root,folder)
    elif action=="score":
        data = json.dumps(score(root,folder),separators=(",",":"),allow_nan=False,default=lambda x:x.tolist())
        with Path(sys.argv[4]).open("xb") as out:
            out.write(gzip.compress(data.encode(),mtime=0))
    else:
        run(root,folder,int(action),int(sys.argv[4]))
