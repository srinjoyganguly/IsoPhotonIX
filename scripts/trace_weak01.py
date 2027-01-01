"""Diagnose missing nodal point DFTs through an independent time integral."""
import gzip
import json
from unittest.mock import patch

import numpy as np
from scripts import sheet_pilot_weak01 as pilot

PLAN = "f3b2fc294ef4299fb299cc55f7313238e2c291bc720645dcaffb01baff91ecde"


def middle(a):
    a = np.asarray(a).squeeze()
    if a.ndim!=1 or len(a)<2:
        raise ValueError(("Short line",a.shape))
    return (a[len(a)//2]+a[(len(a)-1)//2])/2


def fields(row):
    raw = np.asarray(row["data"])
    return raw[...,0]+1j*raw[...,1]


def check(old,same,direct,line,center):
    initial,repeat = fields(old),fields(same)
    if np.all(initial==0):
        stable = bool(np.all(repeat==0))
    else:
        stable = bool(np.max(abs((repeat-initial)/initial[:,1:2]))<=1e-8)
    beta = old["beta"]
    corrected = center/np.cos(beta/(2*old["r"]))**2
    rows = np.stack((direct,line,corrected))
    tests = [pilot.score(v,beta,old["paired"]) for v in rows]
    error = np.max(abs((rows[1:]-direct)/direct[:,1:2]),axis=(1,2))
    passed = stable and all(t["ok"] for t in tests) and error[0]<=1e-7 and error[1]<=2e-4
    return dict(data=np.stack([rows.real,rows.imag],axis=-1).tolist(),tests=tests,error=error.tolist(),
                repeat=stable,passed=bool(passed))


def sample(mp,old):
    from measure_vector_step_meep import FREQ
    r,j,pair = old["r"],old["pol"],old["paired"]
    c = (mp.Ey,mp.Ez)[j]
    pos = [mp.Vector3(x) for x in (-.5,.5,.75)]
    out = []
    last = 0
    dt = .5/r
    sums = np.zeros(3,dtype=complex)

    def tick(sim):
        nonlocal last
        n = sim.timestep()
        if n!=last:
            if n!=last+1:
                raise ValueError(("Missing E",last,n))
            last = n
            sample = np.array([sim.get_field_point(c,t) for t in pos])
            sums[:] += dt/np.sqrt(2*np.pi)*sample*np.exp(1j*pilot.model.g.K*dt*n)

    class Trace(mp.Simulation):
        def run(self,**kw):
            if not out:
                self.trace = [[self.add_dft_fields([c],[FREQ],center=p,
                    size=mp.Vector3(0,2/r if yee else 0),yee_grid=yee,decimation_factor=1)
                    for p in pos] for yee in (True,False)]
            super().run(tick,**kw)
            if last!=self.timestep():
                raise ValueError("End time")
            line,center = ([self.get_dft_array(t,c,0) for t in probes] for probes in self.trace)
            out.append([sums.copy(),list(map(middle,line)),[np.mean(v) for v in center]])

    with patch.object(mp,"Simulation",Trace):
        again = pilot.case(mp,r,j,pair)
    result = check(old,again,*np.swapaxes(out,0,1))
    print("Trace",r,j,pair,result["repeat"],result["error"],result["passed"],flush=True)
    return result


if __name__=="__main__":
    from scripts.review_weaksolid30 import archive
    mp,s = pilot.model.native()
    m = s.m
    rule = m.DOC/"trace-weak01.json"
    src = m.DOC/"sheet-pilot-weak01.json.gz"
    if m.sha(rule)!=PLAN or m.sha(src)!=m.read(rule)["pilot"] or m.sha(pilot.__file__)!=m.read(rule)["worker"]:
        raise ValueError("Protocol")
    data = json.loads(gzip.decompress(src.read_bytes()))
    rows = [sample(mp,v) for v in data["rows"]]
    archive(dict(plan=PLAN,worker=m.sha(__file__),rows=rows,passed=all(k["passed"] for k in rows)),
            m.DOC/"trace-weak01.json.gz")
