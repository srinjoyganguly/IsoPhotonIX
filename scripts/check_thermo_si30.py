"""Check the registered steady Maxwell and heat solutions against collocation."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_bvp

from backend import thin_film, film_heat
from scripts import thermo_si30 as model

DOC = Path("docs/verification")
PLAN = DOC/"thermo-si30-protocol.json"


def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def control():
    base = DOC/"film-heat.json"
    if (sha(PLAN)!="63b4a9511fe573367a5ccacdc3c2665760c249b29d7cfeaba35f0dd5fa621ec0"
            or sha(base)!=json.loads(PLAN.read_bytes())["film"]):
        raise ValueError("Unexpected registration")
    r, = [v for v in json.loads(base.read_bytes())["receipts"] if v["marker"]=="r192"]
    if not r["qualified"] or abs(model.Film().wave-r["wavelength_um"])>1e-12:
        raise ValueError("Changed cold control")
    return r


def continuous(film):
    # x=z/L. Solve the coupled equations in one collocation problem.
    # State = Re E, Im E, Re H, Im H, temperature rise, dT/dx.
    q = np.pi/film.wave
    scale = film.power*5e-7/1.4
    def perm(rise):
        pole = .81*(1-film.eta*rise)
        ratio = 1/(film.wave*pole)
        return 2.25+.8/(1-ratio**2-.06j*ratio/pole)
    def ode(x,y):
        e,h = y[0]+1j*y[1],y[2]+1j*y[3]
        eps = perm(y[4])
        a,b = 1j*q*h,1j*q*eps*e
        return np.array([a.real,a.imag,b.real,b.imag,y[5],-scale*q*eps.imag*abs(e)**2])
    def bc(a,b):
        return [a[0]+a[2]-2,a[1]+a[3],b[0]-b[2],b[1]-b[3],a[4],b[4]]
    x = np.linspace(0,1,81)
    e = np.exp(1j*q*x)
    y = np.vstack([e.real,e.imag,e.real,e.imag,x*0,x*0])
    sol = solve_bvp(ode,bc,x,y,tol=1e-9,max_nodes=10000)
    if not sol.success or np.max(abs(sol.y[4]))>120 or np.min(sol.y[4])< -1e-7:
        raise ArithmeticError(sol.message)
    def values(x):
        y = sol.sol(x)
        e = y[0]+1j*y[1]
        return 300+y[4],e,q*perm(y[4]).imag*abs(e)**2
    r,t = values([0,1])[1]-[1,0]
    nodes,weights = np.polynomial.legendre.leggauss(48)
    A = np.dot(values((nodes+1)/2)[2],weights)/2
    residual = abs(1-abs(r)**2-abs(t)**2-A)
    if scale:
        residual = max(residual,abs((sol.y[5,0]-sol.y[5,-1])/scale-A))
    return values,r,t,A,residual


def evaluate(film):
    ref,r,t,A,closure = continuous(film)
    errors,steps = [],[]
    optical = thermal = 0.
    for n in (24,48,96):
        v = film.steady(n)
        steps.append(v["steps"])
        profile = np.empty(2*n+1)
        profile[::2],profile[1::2] = v["heat_face_temperature_k"],v["heat_mid_temperature_k"]
        exact,e,rho = ref(np.linspace(0,1,2*n+1))
        loss = rho[1::2]
        errors.append([max(abs(profile-exact)),max(abs(v["r"]-r),abs(v["t"]-t)),
                       np.linalg.norm(v["mean_density"]-loss)/np.linalg.norm(loss),
                       max(abs(v["E"]-e[1::2]))])
        optical = max(optical,v["closure"])
        thermal = max(thermal,v["heat_balance"])
    fine = np.array(errors[-1])
    change = max(abs(film.steady(96,350)["heat_mid_temperature_k"]-profile[1::2]))
    order = None
    if film.power:
        order = float(np.min(-np.diff(np.log2(np.array(errors)[:,0]))))
    app = None
    if not film.eta:
        cfg = dict(material=film.material,incident_index=1.,substrate_index=1.,
                   wavelengths_um=[float(film.wave)],thickness_um=.5)
        result, = thin_film.film_spectrum(cfg)["samples"]
        app = max(abs(complex(*result[k])-v[k]) for k in ("r","t"))
    passed = (closure<=1e-8 and optical<=1e-10 and thermal<=1e-10 and change<=1e-7
              and np.all(fine[:3]<=[.01,1e-5,.001]) and (app is None or app<=1e-11)
              and (order is None or order>=1.75))
    return dict(A=A,peak_k=max(profile),phase_rad=np.angle(t),steps=steps,errors=errors,
                order=order,balances=[closure,optical,thermal],warm_delta_k=change,
                cold_delta=app,passed=bool(passed))


def verify():
    cold = control()
    cases = {}
    for key,p,eta,bin_index in [("dark",0,1,4),("one_way",1,0,4),("feedback",1,1,4),
            ("high_fixed",12,0,4),("high",12,1,4),("blue",12,-1,4),("other",6,1,6)]:
        cases[key] = evaluate(model.Film(p*model.I0,eta*model.ETA,bin_index))
    fixed = cases["one_way"]
    diff = [abs(fixed["A"]-cold["integrated_absorptance"]),abs(fixed["peak_k"]-cold["max_temperature_k"])]
    passed = all(v["passed"] for v in cases.values()) and np.all(np.array(diff)<=[.01,.15])
    return dict(native_errors=diff,passed=bool(passed),cases=cases,
                order="A and t phase from continuous fields. Peak K sampled on fine grid. Errors per 24,48,96 "
                      "slices in K, complex amplitudes, density relative L2 and E. Balances continuous, optical, thermal.",
                code=[sha(f) for f in (model.__file__,film_heat.__file__,thin_film.__file__,__file__)],
                protocol=sha(PLAN),numpy=np.__version__,scipy=scipy.__version__)


def save(report,path):
    txt = json.dumps(report,allow_nan=False,separators=(",",":"))
    with path.open("xb") as out:
        out.write(gzip.compress(txt.encode(),mtime=0))
    print(txt)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    save(verify(),args.output)
