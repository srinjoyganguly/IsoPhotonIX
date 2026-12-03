"""Independent 2D TE Maxwell flux for the filed Ansys axial tooth, using one native CPU core."""
import argparse
import json
import os
from pathlib import Path
import time

import meep as mp
import numpy as np


def acquire(resolution, output, phase_index):
    if os.environ.get("OMP_NUM_THREADS")!="1" or resolution not in (48,96):
        raise ValueError("Registered single-core native Meep and exact pitch resolution required")
    from scripts.lumerical_grating3d import model
    m=model(22)
    p=m["period"];wave=1.55
    frequency=p/wave
    kx=frequency*phase_index*np.sin(np.deg2rad(m["angle_deg"]))
    glass=mp.Medium(index=m["fiber_core_n"]);si=mp.Medium(index=m["n_si"]);ox=mp.Medium(index=m["n_oxide"])
    def block(width,zlo,zhi,medium):
        return mp.Block(center=mp.Vector3(0,(zlo+zhi)/(2*p)),size=mp.Vector3(width,(zhi-zlo)/p,mp.inf),material=medium)
    body=[block(mp.inf,-5*p,-1.,si),block(mp.inf,-1.,.7,ox),block(mp.inf,0.,.12,si),block(m["fill"],.12,.22,si)]
    source_dataset=None
    rows={}
    mp.verbosity(0)
    for name,parts in (("source",[]),("device",body)):
        pulse=mp.Source(mp.GaussianSource(frequency,fwidth=.18*frequency,cutoff=5),component=mp.Ez,
              center=mp.Vector3(0,1.65/p),size=mp.Vector3(1,0),amp_func=lambda pt:np.exp(2j*np.pi*kx*pt.x))
        sim=mp.Simulation(cell_size=mp.Vector3(1,10),dimensions=2,resolution=resolution,default_material=glass,
              k_point=mp.Vector3(kx,0),force_complex_fields=True,sources=[pulse],geometry=parts,
              boundary_layers=[mp.PML(1.,direction=mp.Y)],eps_averaging=True)
        monitors=[sim.add_flux(frequency,0,1,mp.FluxRegion(center=mp.Vector3(0,v/p),size=mp.Vector3(1,0),direction=mp.Y))
                  for v in (1.11,-1.78)]
        if name=="device":sim.load_minus_flux_data(monitors[0],source_dataset)
        start=time.perf_counter();sim.run(until_after_sources=120/p);first=[mp.get_fluxes(f)[0] for f in monitors]
        sim.run(until=120/p);last=[mp.get_fluxes(f)[0] for f in monitors]
        rows[name]={"signed_flux":[first,last],"steps":int(sim.fields.t),"elapsed_wall_s":time.perf_counter()-start}
        if name=="source":source_dataset=sim.get_flux_data(monitors[0])
        sim.reset_meep()
    inc=np.asarray(rows["source"]["signed_flux"]);dev=np.asarray(rows["device"]["signed_flux"])
    rt=dev/(-inc[:,0,None]);rt[:,1]*=-1
    report={"solver":"Meep "+mp.__version__,"physical_length_unit_um":p,"wavelength_um":wave,"cells_per_period":resolution,
            "cells_per_um":resolution/p,"top_glass_index":m["fiber_core_n"],"tangential_bloch_cycles_per_period":float(kx),
            "LP01_phase_index":phase_index,"native":rows,"reflection_total":rt[:,0].tolist(),"transmission_total":rt[:,1].tolist(),
            "max_time_difference":float(np.max(abs(rt[1]-rt[0]))),"lossless_closure":float(rt[-1].sum()-1),
            "homogeneous_reference_flux_ratio":float(inc[-1,1]/inc[-1,0]),"postpulse_um_c":[120.,240.]}
    with output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    print(resolution,rt[-1],report["max_time_difference"],report["lossless_closure"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cells-per-period",type=int,choices=(48,96),required=True)
    p.add_argument("--receipt",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();m=json.loads(a.receipt.read_bytes())
    if m["geometry"]!="lumerical" or m["role"]!="reference" or not 1.43482<m["fiber_phase_index"]<1.44427:raise ValueError("Expected native Ansys input fiber")
    acquire(a.cells_per_period,a.output,m["fiber_phase_index"])
