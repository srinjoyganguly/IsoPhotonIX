"""Predict finite-difference temporal and axial phase error before comparing guide transfer."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from measure_open_vector_modes import acquire, CORE, CLAD


def temporal_frequency(omega, dt):
    return 2*np.sin(omega*dt/2)/dt


def discrete_beta(beta, dx):
    if abs(beta*dx/2)>=1:raise ValueError("Axial spatial Nyquist branch is unresolved.")
    return 2*np.arcsin(beta*dx/2)/dx


def homogeneous_check():
    error=[]
    for mesh in (24,32):
        dx=1/mesh;dt=.5/mesh;omega=2*np.pi/1.55
        for n in (1.,1.5,2.4):
            beta=discrete_beta(n*temporal_frequency(omega,dt),dx)
            from_space=2*np.arcsin(dt/(n*dx)*np.sin(beta*dx/2))/dt
            error.append(float(abs(from_space-omega)))
    if max(error)>1e-12:raise ValueError("Homogeneous Yee frequency check failed.")
    return max(error)


def predict(raw,basis):
    raw.mkdir(exist_ok=True,parents=True);rows=[];omega=2*np.pi/1.55
    for r in (24,32):
        wt=temporal_frequency(omega,.5/r);lam=2*np.pi/wt
        for w in (.5,.46):
            key=f"r{r}-w{w}"
            prm=dict(span_um=[3.,3.],grid=[3*r]*2,pml_um=0.,wavelength_um=float(lam),background_index=[CLAD,0.],
                     mode_count=2,guess_index=CORE+.02)
            rec=acquire(raw,key,dict(size_um=[w,.22],index=[CORE,0.]),prm)
            old=json.loads((basis/f"r{r}-w{w}-m64"/"receipt.json").read_bytes())
            for i,pol in enumerate(("TE","TM")):
                b=rec["modes"][i]["beta"][0] if "beta" in rec["modes"][i] else wt*rec["modes"][i]["n_eff"][0]
                old_b=omega*old["modes"][i]["n_eff"][0]
                pred=discrete_beta(b,1/r)
                rows.append(dict(mesh=r,width_nm=round(1000*w),polarization=pol,lambda_temporal_um=float(lam),
                            beta_at_physical_frequency_per_um=old_b,beta_at_temporal_equivalent_per_um=b,
                            predicted_yee_beta_per_um=float(pred),temporal_shift_per_um=float(b-old_b),
                            axial_shift_per_um=float(pred-b),native_temporal_basis_sha256=rec["array_sha256"]))
    return dict(homogeneous_roundtrip_max_frequency_error=homogeneous_check(),predictions=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("basis",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});a.output.write_text(json.dumps(predict(a.raw,a.basis),separators=(",",":"),allow_nan=False)+"\n")
