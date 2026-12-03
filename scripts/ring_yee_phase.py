"""Predict native straight-guide propagation by an independent discrete axial/time dispersion relation."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_ring_filed_mode import FSP_SHA,ROOT,coordinates,numeric,verified
from scripts.loaded_ring_x_registration import digest,key,read
from scripts.loaded_ring_x_spectra import spectra,straight


def axial_index(n,omega_over_c,dx,dt_c):
    """Physical beta/k0 from a transverse solution at the discrete time frequency, lengths in um."""
    kd=omega_over_c*np.sinc(omega_over_c*dt_c/(2*np.pi))
    v=kd*n*dx/2
    if abs(v)>=1:raise ValueError("Axial branch is above the pass band.")
    return 2*np.arcsin(v)/(dx*omega_over_c)


def transverse(tensor,grid,frequency):
    from tidy3d import ModeSpec
    from tidy3d.components.mode.solver import compute_modes
    u,v,w=tensor
    zero=np.zeros_like(w)
    f,n,_=compute_modes(eps_cross=[u,zero,zero,zero,v,zero,zero,zero,w],coords=grid,freq=frequency,
        mode_spec=ModeSpec(num_modes=4,precision="double"),precision="double",direction="+")
    out=[]
    for j,idx in enumerate(n):
        p=np.sum(abs(f[0,:2,:,:,0,j])**2,axis=(1,2))
        if idx.real>1.4441 and abs(idx.imag)<1e-8 and p[0]/p.sum()>.65:
            out.append(float(idx.real))
    if len(out)!=1:raise ValueError("No unique bound TE eigenmode.")
    return out[0]


def predictions(eps,coords,wave,dx,dt):
    k0=2*np.pi/wave
    kd=k0*np.sinc(k0*dt/(2*np.pi))
    freq=299792458e6/wave
    n=transverse(eps,coords,freq)
    nt=transverse(eps,coords,freq*kd/k0) if dt else n
    return dict(continuous=n,temporal_only=nt*kd/k0,axial_only=axial_index(n,k0,dx,0),full=axial_index(nt,k0,dx,dt))


def local(data,mesh,waves):
    record,path=read(data,key(mesh,"bottom-reference"))
    with np.load(path,allow_pickle=False) as raw:
        eps=raw["permittivity_cross_section"]
        # Include the complete incident bandwidth for the original branch and health tests.
        dense=np.unique(np.r_[np.linspace(1.5,1.6,301),waves])
        signals=spectra(raw,dense)
        neff=np.interp(dense,[1.49,1.52,1.55,1.58,1.61],raw["mode_neff"][0])
    straight_data=straight(dict(receipt=record,signals=signals,neff=neff),dense)
    _,ny,nz=eps.shape
    dy=1/mesh
    y=(np.arange(ny+1)-ny/2)*dy
    z=(np.arange(nz+1)-nz/2)*dy
    g=record["config"]["geometry"]
    dt=record["native"]["time_step_um_c"]
    cases={}
    for width in (1.45,1.65):
        def loc(axis,x):return int(np.argmin(abs(axis-x)))
        yl,yh=(loc(y,x-g["bus_y_um"]) for x in (-width,width))
        zl,zh=(loc(z,x) for x in (-width,width))
        grid=[y[yl:yh+1],z[zl:zh+1]]
        tensor=eps[[1,2,0],yl:yh,zl:zh]
        rows=[]
        for wave in waves:
            i=np.searchsorted(dense,wave)
            obs=straight_data["beta"][:,i]*wave/(2*np.pi)
            theory=predictions(tensor,grid,wave,dy,dt)
            rows.append(dict(wavelength_um=float(wave),native_neff=obs.tolist(),native_valid=bool(straight_data["valid"][i]),
                theory=theory,error_full_all_windows=(theory["full"]-obs).tolist()))
        cases[str(width)]=rows
    crop=np.max([abs(a["theory"]["full"]-b["theory"]["full"]) for a,b in zip(*cases.values(),strict=True)])
    residual=max(abs(e) for rows in cases.values() for r in rows for e in r["error_full_all_windows"])
    valid=all(r["native_valid"] for rows in cases.values() for r in rows)
    return dict(arrays_sha256=record["arrays_sha256"],acquisition_id=record["native"]["performance"]["acquisition_id"],
        dt_um_c=dt,dx_um=dy,port_x_um=record["native_port_planes_x_um"][:2],cases=cases,max_full_residual=residual,
        max_box_change=crop,all_reference_rules_valid=valid,qualified=bool(valid and crop<=.0005 and residual<=.0015))


def run(data,project):
    folder=ROOT/"docs"/"verification"
    file=folder/"v013-ring-project-audit.json"
    old=json.loads(file.read_bytes())
    wave=old["port_modes"][0]["mode_wavelength_um"]
    waves=wave+np.arange(-2,3)*.001
    fitted={str(mesh):local(data,mesh,waves) for mesh in (20,24)}
    b=verified(project,FSP_SHA);y,z,yt,zt=coordinates(b)
    coords=[np.r_[y,2*yt[-1]-y[-1]],np.r_[z,2*zt[-1]-z[-1]]]
    eps=[numeric(b,"index yComp")[1:,:]**2,numeric(b,"index zComp")[:,1:]**2,numeric(b,"index xComp")**2]
    dx=.001*old["grid"]["x"]["step_at_guide_center_nm"]
    min_steps=np.array([v["minimum_step_nm"]*.001 for v in old["grid"].values()])
    courant_bound=float(1/np.sqrt(np.sum(min_steps**-2)))
    vendor={str(t):predictions(eps,coords,wave,dx,t) for t in (0,courant_bound)}
    return dict(sources=dict(project=FSP_SHA,project_scalars=digest(file),script=digest(Path(__file__)),
        protocol=digest(folder/"ring-yee-phase-protocol.json")),local=fitted,
        vendor_frozen_bulk_yee_control=dict(wavelength_um=wave,axial_step_um=dx,courant_limit_um_c=courant_bound,endpoints=vendor),
        scope="Native reference time signals are independent of the frequency-domain calculation. Filed-project results assume standard second-order Yee with the stored port material held frozen. Two endpoints bracket the sampled timestep sensitivity; vendor simulation material updates, actual timestep and originating S-file revision remain uncertain.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("project",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.data,a.project),separators=(",",":"),allow_nan=False)+"\n")
