"""Independent plane-wave direction and phase test for Yee sheet currents."""
import numpy as np
from scripts import map_weak01 as model

PLAN = "4a1b61d32c7113c4de9011e90f6099f2231c30e5150bd93af86e45c70b092557"


def sheets(ey,ez,hy,hz,phase):
    # Order Ey, Ez, Hy, Hz. Magnetic source location x0−h/2.
    return -hz*phase,hy*phase,ez,-ey


def score(data,beta,paired):
    left,right,other = data.T
    if np.any(right==0):
        return dict(ratio=None,error=None,ok=False)
    n = np.angle(other/right)/(.25*model.g.K)
    ratio = abs(left/right)
    error = n-beta/model.g.K
    ok = max(abs(error))<=8e-5 and max(abs(ratio-int(not paired)))<=2e-4
    return dict(ratio=ratio.tolist(),error=error.tolist(),ok=bool(ok))


def case(mp,r,j,paired):
    from measure_vector_step_meep import FREQ
    k,n = model.g.K,np.sqrt(model.g.B)
    beta = 2*r*np.arcsin(2*n*np.sin(k/(4*r)))
    c = [mp.Ey,mp.Ez,mp.Hy,mp.Hz]
    ey,ez = np.eye(2)[j]
    amplitudes = sheets(ey,ez,-n*ez,n*ey,np.exp(-.5j*beta/r))
    sources = [mp.Source(mp.GaussianSource(FREQ,fwidth=.22,cutoff=3.5),component=c[i],amplitude=a,
                         center=mp.Vector3(-.5/r if i>=2 else 0),size=mp.Vector3(0,1))
               for i,a in enumerate(amplitudes) if a and (i<2 or paired)]
    sim = mp.Simulation(cell_size=mp.Vector3(8,1),resolution=r,Courant=.5,k_point=mp.Vector3(),
                        default_material=mp.Medium(epsilon=model.g.B),sources=sources,
                        boundary_layers=[mp.PML(1.5,direction=mp.X)])
    try:
        probes = [sim.add_dft_fields([c[j]],[FREQ],center=mp.Vector3(x),size=mp.Vector3(),
                                     yee_grid=True,decimation_factor=1) for x in (-.5,.5,.75)]
        raw = []
        for window in (dict(until_after_sources=35),dict(until=30)):
            sim.run(**window)
            raw.append([np.mean(sim.get_dft_array(p,c[j],0)) for p in probes])
    finally:
        sim.reset_meep()
    data = np.asarray(raw)
    record = dict(r=r,pol=j,paired=paired,data=np.stack((data.real,data.imag),axis=-1).tolist(),
                  beta=beta,**score(data,beta,paired))
    print(r,j,paired,record["ratio"],record["error"],record["ok"],flush=True)
    return record


def study():
    from scripts.review_weaksolid30 import archive
    mp,s = model.native()
    m = s.m
    p = m.DOC/"sheet-pilot-weak01.json"
    if m.sha(p)!=PLAN or m.sha(model.__file__)!=m.read(p)["source"]:
        raise ValueError("Pilot identity")
    rows = [case(mp,r,j,b) for r in (16,32) for j in (0,1) for b in (False,True)]
    archive(dict(plan=PLAN,worker=m.sha(__file__),rows=rows,passed=all(v["ok"] for v in rows)),
            m.DOC/"sheet-pilot-weak01.json.gz")


if __name__=="__main__":
    study()
