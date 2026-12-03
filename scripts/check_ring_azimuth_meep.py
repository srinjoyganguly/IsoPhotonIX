"""Independent full-wave angular receiver sign and phase check in a symmetric planar ring."""
import argparse
import datetime
import json
from pathlib import Path
import time

import meep as mp
import numpy as np

from scripts.check_ring_spatial_fields import bilinear
from scripts.loaded_ring_x_registration import ROOT, digest
from scripts.ring_azimuthal_receiver import ANGLES, OFFSETS, direction_cell

PROTOCOL=ROOT/"docs/verification/ring-azimuth-meep-protocol.json"
M=21
R=3.1
TARGET=.27*np.exp(.61j)


def simulate(mesh,mix,output):
    start=time.monotonic()
    cpu_start=time.process_time()
    ratio=TARGET if mix else 0j
    frequency=1/1.55
    def current(pt):
        phi=np.arctan2(pt.y,pt.x)
        radial=np.exp(-((np.hypot(pt.x,pt.y)-R)/.07)**2)
        return radial*(np.exp(1j*M*phi)+ratio*np.exp(-1j*M*phi))
    source=mp.Source(mp.GaussianSource(frequency=frequency,fwidth=.14,cutoff=4),
                     component=mp.Hz,center=mp.Vector3(),size=mp.Vector3(7.1,7.1),amp_func=current)
    cladding=mp.Medium(index=1.4)
    ring=[mp.Cylinder(radius=R+.2,material=mp.Medium(index=2)),
          mp.Cylinder(radius=R-.2,material=cladding)]
    sim=mp.Simulation(cell_size=mp.Vector3(8.8,8.8),resolution=mesh,geometry=ring,
                      default_material=cladding,boundary_layers=[mp.PML(.8)],sources=[source],
                      dimensions=2,force_complex_fields=True)
    dft=sim.add_dft_fields([mp.Hz],frequency,0,1,center=mp.Vector3(),size=mp.Vector3(6.7,6.7),decimation_factor=1)
    sim.run(until_after_sources=25)
    theta=np.arange(ANGLES)*2*np.pi/ANGLES
    rows=[];maps=[];ticks=None
    for extra in (25,50):
        if extra==50:
            sim.run(until=25)
        field=sim.get_dft_array(dft,mp.Hz,0)
        x,y,_,_=sim.get_array_metadata(dft_cell=dft)
        if field.shape!=(len(x),len(y)) or not np.isfinite(field).all():
            raise ValueError("Native complex Hz plane or its physical coordinates are invalid.")
        if not np.all(np.diff(x)>0) or not np.all(np.diff(y)>0):
            raise ValueError("Invalid Meep DFT axes.")
        for offset in OFFSETS:
            r=R+offset
            i=np.interp(r*np.cos(theta),x,np.arange(len(x)))
            j=np.interp(r*np.sin(theta),y,np.arange(len(y)))
            a=direction_cell(bilinear(field,i,j),M)
            ratio_measured=complex(*a["ratio_real_imag"])
            err=abs(ratio_measured-ratio)
            angle=abs(np.angle(ratio_measured*ratio.conjugate())) if mix else None
            rows.append(dict(radius_um=r,after_source_um_over_c=extra,native_time_um_over_c=sim.meep_time(),
                             m=M,ratio_real_imag=a["ratio_real_imag"],error=float(err),relative_phase_error_rad=angle,
                             pass_control=bool(err<=.02 and (not mix or angle<=.05))))
        maps.append(field);ticks=(x,y)
    name=f"r{mesh}-"+("mixture" if mix else "positive")
    raw=output/(name+".npz")
    with raw.open("xb") as f:
        np.savez_compressed(f,x_um=ticks[0],y_um=ticks[1],Hz_DFT=np.stack(maps),radius_um=R,m=M)
    report=dict(mesh_cells_per_um=mesh,physical_width_um=8.8,native_grid_xy=[sim.fields.gv.nx(),sim.fields.gv.ny()],
                source_ratio_real_imag=[ratio.real,ratio.imag],complex_fields=True,ratio_measurements=rows,
                native_dt_um_over_c=sim.fields.dt,steps=sim.fields.t,native_time_um_over_c=sim.meep_time(),
                source_sha256=digest(Path(__file__)),protocol_sha256=digest(PROTOCOL),field_sha256=digest(raw),
                cpu_process_seconds=time.process_time()-cpu_start,elapsed_wall_seconds=time.monotonic()-start,
                meep_version=mp.__version__,all_six_pass=all(v["pass_control"] for v in rows))
    sim.reset_meep()
    return report


def run(output,report):
    output.mkdir(parents=True,exist_ok=True)
    rows={}
    for r in (24,32):
        for mix in (False,True):
            key=f"r{r}-"+("mixture" if mix else "positive")
            saved=output/(key+".json");raw=output/(key+".npz")
            if saved.is_file():
                current=json.loads(saved.read_bytes())
                if current["field_sha256"]!=digest(raw) or current["source_sha256"]!=digest(Path(__file__)):
                    raise ValueError("Existing signed field checkpoint or numerical source differs.")
            else:
                current=simulate(r,mix,output)
                with saved.open("x") as f:
                    json.dump(current,f,allow_nan=False,indent=2)
            rows[key]=current
    result=dict(meep_method="https://meep.readthedocs.io/en/stable/Python_User_Interface/",
                source_sha256=digest(Path(__file__)),protocol_sha256=digest(PROTOCOL),cases=rows,
                all_four_fullwave_cases_pass=all(c["all_six_pass"] for c in rows.values()),
                comparison="Square symmetry and mirror symmetry predict the same transfer for the two signed order-21 sectors of this isolated planar benchmark. The ratio is measured from simulated complex fields.")
    report.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path);p.add_argument("report",type=Path)
    a=p.parse_args();mp.verbosity(0);run(a.output,a.report)
