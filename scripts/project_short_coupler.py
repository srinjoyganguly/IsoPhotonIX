"""Open the held-out monitors only after replaying the frozen dispersion predictions."""
import argparse
import gzip
import subprocess
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from scripts.measure_short_coupler import BASE, PLAN, checked, control, digest, native, solver
from scripts.predict_short_coupler import baseline

PREDICTION = PLAN.with_name("circuit-junction-prediction.json.gz")


def project(root,m,prediction=PREDICTION):
    verify = ("import sys; from scripts.predict_short_coupler import encoded, forecast, Path; "
              "sys.stdout.buffer.write(encoded(forecast(Path(sys.argv[1]))))")
    replay=subprocess.check_output([".venv/bin/python","-B","-c",verify,str(root)])
    if ((prediction==PREDICTION and digest(prediction)!="8376c57e95d2f73c6e2bcf6ea8b772d1348f9cc63204a95683c27afb5b41ff8b")
            or gzip.decompress(replay)!=gzip.decompress(prediction.read_bytes())):
        raise ValueError("Forecast not reproduced")
    folder=root/f"r{m}"
    info=checked(folder,m)
    target=folder/"projection.json"
    if target.exists():
        raise FileExistsError(target)
    source=BASE/f"r{m}-n1/left_lower-monitors.npz"
    prior=baseline(m)
    _,ref=control(m)
    mp=solver()
    from meep.simulation import FluxData
    mp.verbosity(0)
    start=perf_counter()
    model=info["model"]
    sim,mon=native.build_simulation(mp,model,0,m,False)
    def amplitude(i,d,sign):
        port=model["ports"][i]
        monitor=mon[i]
        sim.load_flux_data(monitor,d)
        check=sim.get_flux_data(monitor)
        np.testing.assert_array_equal(check.E,d.E)
        np.testing.assert_array_equal(check.H,d.H)
        a,index,ey,edge=native.project(mp,sim,monitor,port,model,sign,m)
        return a,np.array(mp.get_fluxes(monitor))*sign,min(ey),max(edge)
    try:
        with np.load(ref) as reference, np.load(source) as original, np.load(folder/"fields.npz") as raw:
            frequencies=np.asarray(mp.get_flux_freqs(mon[0]))
            np.testing.assert_array_equal(raw["frequencies"],frequencies)
            np.testing.assert_allclose(frequencies,model["frequency_per_um"],atol=2e-15,rtol=0)
            incident,inpower,pol,bound=amplitude(0,FluxData(E=reference["E"],H=reference["H"]),1)
            repeat=np.max(abs(incident/reference["incident"]-1))
            old,new,flux=[],[],[]
            for i,p in enumerate(model["ports"]):
                sign=-p["inward_sign"]
                a,_,_,_=amplitude(i,FluxData(E=original[f"port{i+1}_E"],H=original[f"port{i+1}_H"]),sign)
                old.append(a/incident)
                amp,power,f,edge=amplitude(i,FluxData(E=raw[f"E{i}"],H=raw[f"H{i}"]),sign)
                new.append(amp/incident)
                flux.append(power/inpower)
                pol,bound=min(pol,f),max(bound,edge)
        recorded=native.as_pairs
        result=dict(measured=recorded(np.array(new).T),repeat=recorded(np.array(old).T),
                    projection_max_change=float(np.max(abs(np.array(old).T-prior))),
                    incident_change=float(repeat),minimum_Ey=float(pol),maximum_edge=float(bound),
                    aperture_flux_ratio=np.array(flux).T.tolist(),incident_flux=inpower.tolist(),
                    raw=info["raw"],forecast=digest(prediction),projector=digest(Path(__file__)),
                    mesh=m,seconds=perf_counter()-start,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with target.open("x") as f:
            json.dump(result,f,allow_nan=False)
        with target.with_suffix(".sha256").open("x") as f:
            f.write(digest(target))
        print(m,"signed repeat",result["projection_max_change"],"reference",repeat,flush=True)
    finally:
        sim.reset_meep()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("mesh",type=int,choices=(16,20))
    p.add_argument("--prediction",type=Path,default=PREDICTION)
    a=p.parse_args()
    project(a.root,a.mesh,a.prediction)
