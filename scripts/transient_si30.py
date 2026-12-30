"""Recompute optical absorption at the implicit end of each thermal time step."""
import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from scripts import check_thermo_si30 as c
from scripts import heat_volume as volume

C,K,L = 1.6e6,1.4,.5e-6
TAU = C*L**2/(np.pi**2*K)


def independent_source(theta,wave):
    # Reference field matching from the exit. The loss per slice is the
    # difference of face Poynting fluxes normalised by inferred input power.
    f = 1/wave
    w2 = (.81*(1-5e-4*theta))**2
    n = np.sqrt(2.25+.8*w2/(w2-f*f-.06j*f))
    phase = np.pi*f*n/len(n)
    a,b = np.cos(phase),-1j*np.sin(phase)
    e = h = 1.
    flux = np.ones(len(n)+1)
    for i in reversed(range(len(n))):
        e,h = a[i]*e+b[i]*h/n[i],a[i]*h+b[i]*n[i]*e
        flux[i] = (e*h.conjugate()).real
    return -np.diff(flux)*4/abs(e+h)**2*(2.4e9*len(n)/L)


def diffusion(theta):
    # Fixed 300 K faces through half-cell resistances.
    return np.diff(np.r_[-theta[0],theta,-theta[-1]],n=2)*(len(theta)/L)**2


def reference(n,wave):
    def rate(time,theta):
        return TAU/C*(K*diffusion(theta)+independent_source(theta,wave))
    sol = solve_ivp(rate,(0.,1.),np.zeros(n),method="Radau",atol=1e-10,rtol=1e-9,
                    t_eval=np.linspace(0,1,161))
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol.y.T


def run(film,n,steps,target):
    shape = 3,2,n
    dt = TAU/steps
    previous = np.full(shape,300.)
    a = np.zeros((steps+1,n))
    worst = np.zeros(4)
    for j in range(1,steps+1):
        trial = previous
        for it in range(50):
            light = film.fields(trial.mean((0,1)))
            q = np.broadcast_to(light["generation_w_m3"],shape)
            v = volume.solve([2,2,.5],q,K,C,previous,[300]*6,[0]*4+[np.inf]*2,dt,1)
            end = v["temperature_k"][-1]
            if np.max(abs(trial-end))<=1e-9:
                break
            trial = end
        else:
            raise ArithmeticError(f"Coupling failed at step {j}")
        spread = np.ptp(end,axis=(0,1)).max()
        theta = a[j] = end.mean((0,1))-300
        rhs = independent_source(theta,film.wave)
        error = rhs+K*diffusion(theta)-C*(theta-a[j-1])/dt
        residual = abs(error).sum()/rhs.sum()
        power = v["source_w"]
        balance = abs(v["outward_w"].sum()+v["storage_w"][0]-power)/power
        worst = np.maximum(worst,[spread,residual,balance,it+1])
        previous = end
    ref = target[::160//steps]
    peak = a[-1].max()
    return a,dict(steps=steps,slices=n,peak=peak,error=np.max(abs(a-ref)),
                  peak_error=abs(peak/ref[-1].max()-1),worst=worst.tolist())


def verify(profiles):
    c.control()
    film = c.model.Film(2.4e9)
    cases,fields = [],{}
    for n in (24,48):
        ref = fields[f"radau_{n}"] = reference(n,film.wave)
        for steps in ([40,80,160] if n==24 else [160]):
            x,row = run(film,n,steps,ref)
            fields[f"backward_euler_{n}_{steps}"] = x
            cases.append(row)
    order = -np.diff(np.log2([r["error"] for r in cases[:3]]))
    mesh = abs(cases[-2]["peak"]/cases[-1]["peak"]-1)
    passed = (min(order)>=.9 and mesh<=.02 and all(v["peak_error"]<=.01 for v in cases[-2:])
              and max(max(v["worst"][:3]) for v in cases)<=1e-8)
    if profiles:
        with profiles.open("xb") as f:
            np.savez_compressed(f,tau_s=TAU,**fields)
    return dict(protocol=c.sha(c.PLAN),code=[c.sha(p) for p in
                (__file__,volume.__file__,c.model.__file__,c.__file__)],
                numpy=np.__version__,scipy=c.scipy.__version__,tau_s=TAU,
                units="Rise and full path error in K, peak error relative. Worst lateral spread K, "
                      "normalised local residual, global imbalance, implicit iterations.",
                cases=cases,order=order.tolist(),mesh=mesh,passed=bool(passed))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--profiles",type=Path)
    args = p.parse_args()
    c.save(verify(args.profiles),args.output)
